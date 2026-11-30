from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "noro-bands-reversal"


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


class _WilderRsi:
    """Pine-compatible RSI based on a Wilder moving average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self.reset()

    def update(self, close: float) -> None:
        if self._previous is None:
            self._previous = close
            return
        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self._period:
                return
            self._average_gain = sum(self._seed_gains) / self._period
            self._average_loss = sum(self._seed_losses) / self._period
        else:
            self._average_gain = (
                self._average_gain * (self._period - 1) + gain
            ) / self._period
            self._average_loss = (
                self._average_loss * (self._period - 1) + loss
            ) / self._period
        if self._average_loss == 0.0:
            self.value = 100.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            ratio = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + ratio)
        self.initialized = True

    def reset(self) -> None:
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous: float | None = None
        self.value = 50.0
        self.initialized = False


class _SignalEngine:
    """Advance the source indicators once per completed bar."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._channel_closes: deque[float] = deque(maxlen=period)
        self._distances: deque[float] = deque(maxlen=period)
        self._mac_closes: deque[float] = deque(maxlen=10)
        self._body_distances: deque[float] = deque(maxlen=100)
        self._rsi = _WilderRsi(2)
        self._trend: int | None = None
        self._previous_body_low: float | None = None

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
        *,
        use_color_bar: bool,
        use_crypto_bottom: bool,
        use_rsi: bool,
    ) -> tuple[bool, bool]:
        self._rsi.update(close)

        self._mac_closes.append(close)
        body_distance: float | None = None
        if len(self._mac_closes) == 10:
            body_distance = abs(close - sum(self._mac_closes) / 10.0)
            self._body_distances.append(body_distance)

        self._channel_closes.append(close)
        high_band: float | None = None
        low_band: float | None = None
        if len(self._channel_closes) == self.period:
            channel_high = max(self._channel_closes)
            channel_low = min(self._channel_closes)
            center = (channel_high + channel_low) / 2.0
            self._distances.append(abs(close - center))
            if len(self._distances) == self.period:
                average_distance = sum(self._distances) / self.period
                high_band = center + average_distance
                low_band = center - average_distance
                if close < low_band and high < high_band:
                    self._trend = -1
                elif close > high_band and low > low_band:
                    self._trend = 1

        trend_long = bool(
            self._trend == 1
            and high_band is not None
            and ((close < open_price or not use_color_bar) or close < high_band)
        )
        trend_short = bool(
            self._trend == -1
            and low_band is not None
            and ((close > open_price or not use_color_bar) or close > low_band)
        )

        body_low = min(open_price, close)
        crypto_bottom = bool(
            use_crypto_bottom
            and body_distance is not None
            and len(self._body_distances) == 100
            and self._previous_body_low is not None
            and body_distance > (sum(self._body_distances) / 100.0) * 3.0
            and body_low < self._previous_body_low
            and self._rsi.initialized
            and self._rsi.value < 10.0
        )
        fast_rsi = bool(use_rsi and self._rsi.initialized and self._rsi.value < 5.0)
        self._previous_body_low = body_low
        return trend_long or crypto_bottom or fast_rsi, trend_short

    def reset(self) -> None:
        self._channel_closes.clear()
        self._distances.clear()
        self._mac_closes.clear()
        self._body_distances.clear()
        self._rsi.reset()
        self._trend = None
        self._previous_body_low = None


class NoroBandsReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 20
    enable_long: bool = True
    enable_short: bool = True
    use_color_bar: bool = True
    use_crypto_bottom: bool = True
    use_rsi: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class NoroBandsReversal(Strategy):
    """Daily dual-track reversal strategy from FMZ strategy 435898.

    The source combines a price channel deviation band, a two-period Wilder RSI,
    and a CryptoBottom condition. Opposite signals reverse the current net
    position, matching Pine strategy entry behavior with pyramiding disabled.
    When both directions signal on one bar, short wins because its source entry
    statement is evaluated after the long entry statement.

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

    def __init__(self, config: NoroBandsReversalConfig) -> None:
        super().__init__(config)
        if int(config.period) < 2 or int(config.period) > 200:
            raise ValueError("period must be between 2 and 200")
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
        self._signals = _SignalEngine(int(config.period))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        result = self._advance(bar, trade=True)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or (
            (is_long or is_short) and self._stop_required(bar, 1 if is_long else -1)
        ):
            self._latch_exit()
            return
        if result is None or self._has_pending():
            return
        long_signal, short_signal = result
        if short_signal and self.config.enable_short:
            if is_long:
                self._reverse(OrderSide.SELL, bar.close.as_double())
            elif not is_short:
                self._submit_entry_order(OrderSide.SELL, bar.close.as_double())
        elif long_signal and self.config.enable_long:
            if is_short:
                self._reverse(OrderSide.BUY, bar.close.as_double())
            elif not is_long:
                self._submit_entry_order(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        signals = self._signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            use_color_bar=bool(self.config.use_color_bar),
            use_crypto_bottom=bool(self.config.use_crypto_bottom),
            use_rsi=bool(self.config.use_rsi),
        )
        return signals if trade else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
