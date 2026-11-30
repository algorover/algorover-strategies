from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "noro-bands-trend-following-strategy"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class NoroBandsTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 20
    allow_long: bool = True
    allow_short: bool = True
    use_candle_color: bool = True
    use_crypto_bottom: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


@dataclass(frozen=True)
class _Signal:
    long: bool
    short: bool


class _NoroBandsState:
    """Replicate the recursive Pine calculations one completed bar at a time."""

    def __init__(self, period: int) -> None:
        if period < 2:
            raise ValueError("period must be at least 2")
        self.period = period
        self._closes: deque[float] = deque(maxlen=max(period, 10) + 1)
        self._distances: deque[float] = deque(maxlen=period)
        self._cb_lengths: deque[float] = deque(maxlen=100)
        self._previous_body_low: float | None = None
        self._previous_close: float | None = None
        self._fast_up: float | None = None
        self._fast_down: float | None = None
        self._seed_up: deque[float] = deque(maxlen=2)
        self._seed_down: deque[float] = deque(maxlen=2)
        self.trend: int | None = None

    def update(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
        use_candle_color: bool,
        use_crypto_bottom: bool,
    ) -> _Signal:
        previous_body_low = self._previous_body_low
        fast_rsi = self._update_fast_rsi(close)
        self._closes.append(close)

        crypto_bottom = False
        if len(self._closes) >= 10:
            moving_average = sum(list(self._closes)[-10:]) / 10.0
            cb_length = abs(close - moving_average)
            self._cb_lengths.append(cb_length)
            if len(self._cb_lengths) == 100 and previous_body_low is not None and fast_rsi is not None:
                cb_average = sum(self._cb_lengths) / 100.0
                crypto_bottom = (
                    close < open_
                    and cb_length > cb_average * 3.0
                    and min(open_, close) < previous_body_low
                    and fast_rsi < 10.0
                )

        high_band: float | None = None
        low_band: float | None = None
        if len(self._closes) >= self.period:
            channel = list(self._closes)[-self.period :]
            center = (max(channel) + min(channel)) / 2.0
            self._distances.append(abs(close - center))
            if len(self._distances) == self.period:
                distance_average = sum(self._distances) / float(self.period)
                high_band = center + distance_average
                low_band = center - distance_average

        if high_band is not None and low_band is not None:
            if close < low_band and high < high_band:
                self.trend = -1
            elif close > high_band and low > low_band:
                self.trend = 1

        band_long = bool(
            self.trend == 1
            and high_band is not None
            and ((close < open_ or not use_candle_color) or close < high_band)
        )
        band_short = bool(
            self.trend == -1
            and low_band is not None
            and ((close > open_ or not use_candle_color) or close > low_band)
        )
        self._previous_body_low = min(open_, close)
        return _Signal(
            long=band_long or (crypto_bottom and use_crypto_bottom),
            short=band_short,
        )

    def _update_fast_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        up = max(change, 0.0)
        down = max(-change, 0.0)
        if self._fast_up is None or self._fast_down is None:
            self._seed_up.append(up)
            self._seed_down.append(down)
            if len(self._seed_up) < 2:
                return None
            self._fast_up = sum(self._seed_up) / 2.0
            self._fast_down = sum(self._seed_down) / 2.0
        else:
            self._fast_up = (self._fast_up + up) / 2.0
            self._fast_down = (self._fast_down + down) / 2.0

        if self._fast_down == 0.0:
            return 100.0
        if self._fast_up == 0.0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + self._fast_up / self._fast_down))


class NoroBandsTrendFollowing(Strategy):
    """Noro Bands trend entries with the optional CryptoBottom long signal.

    The source uses completed 15-minute bars, recursive trend state, and
    full-equity market entries with pyramiding disabled. Opposite entries reverse
    the current net position. It defines no stop-loss or take-profit orders.

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` 1.0 of initial capital replaces the full-balance
    ``notional_fraction``; entries are rejected while current equity is below
    the target notional). A reversal closes the old side reduce-only first and
    opens the new side only once flat with nothing pending. Added
    ``stop_loss_pct`` loss exit from the actual average fill on completed bars;
    it, or a position without an average entry (e.g. after a restart), cancels
    open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: NoroBandsTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = _NoroBandsState(int(config.period))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, execute=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, execute=True)

    def _risk_exit_required(self, bar: Bar) -> bool:
        """Latch the stop exit; True means no entry may run on this bar."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (
            (is_long or is_short) and self._stop_required(bar, 1 if is_long else -1)
        ):
            self._latch_exit()
            return True
        return False

    def _advance(self, bar: Bar, *, execute: bool) -> None:
        close = bar.close.as_double()
        signal = self._state.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            use_candle_color=self.config.use_candle_color,
            use_crypto_bottom=self.config.use_crypto_bottom,
        )
        if not execute or self._risk_exit_required(bar) or self._has_pending():
            return

        # Pine evaluates the short entry after the long entry on the same bar.
        if signal.short and self.config.allow_short:
            self._target_side(OrderSide.SELL, close)
        elif signal.long and self.config.allow_long:
            self._target_side(OrderSide.BUY, close)

    def _target_side(self, side: OrderSide, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._reverse(side, price)
            return
        self._submit_entry_order(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry_order(self, side: OrderSide, price: float) -> bool:
        """Size one opening order through the managed decision, then submit it."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; the new side opens only once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._submit_entry_order(side, price)

    def _stop_required(self, bar: Bar, side: int) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._state = _NoroBandsState(int(self.config.period))
        self._exit_pending = False
        self._deferred_entry = None
