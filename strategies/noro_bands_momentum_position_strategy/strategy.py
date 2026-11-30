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


STRATEGY_SLUG = "noro-bands-momentum-position-strategy"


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


class NoroBandsMomentumPositionStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 20
    allow_long: bool = True
    allow_short: bool = True
    use_color_bar: bool = True
    use_crypto_bottom: bool = True
    use_rsi: bool = True
    use_min_max: bool = True
    use_pyramiding: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 210
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


@dataclass(frozen=True)
class _Signals:
    """Return structure for one completed bar's executable direction signals."""

    long: bool
    short: bool
    trend: int | None
    fast_rsi: float | None


class NoroBandsMomentumPositionStrategy(Strategy):
    """Daily Noro Bands momentum and reversal strategy.

    The port follows FMZ strategy 439181 on one-day bars. Pine v2 uses the
    default ``pyramiding=0`` because the strategy declaration does not override
    it. Same-side ``strategy.entry`` calls therefore do not add exposure. The
    source's average-price clauses can only trigger such rejected same-side
    calls, so executable signals require no local average-price approximation.
    Opposite signals reverse the current net position.

    The source defines no stop-loss or take-profit orders. Positions remain open
    until an opposite signal, the added stop, or strategy shutdown.

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` replaces the account-balance ``notional_fraction``). A
    reversal closes the old side reduce-only first and opens the new side only
    once flat with nothing pending. Added ``stop_loss_pct`` loss exit from the
    actual average fill on completed bars; it, or a position without an average
    entry (e.g. after a restart), cancels open orders and latches reduce-only
    closes until flat. ``use_pyramiding`` stays inert as before (Pine
    ``pyramiding=0``).
    """

    def __init__(self, config: NoroBandsMomentumPositionStrategyConfig) -> None:
        super().__init__(config)
        if not 2 <= int(config.period) <= 200:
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
        self._closes: deque[float] = deque(maxlen=max(10, int(config.period)))
        self._distances: deque[float] = deque(maxlen=int(config.period))
        self._crypto_distances: deque[float] = deque(maxlen=100)
        self._previous_close: float | None = None
        self._previous_body_high: float | None = None
        self._previous_body_low: float | None = None
        self._rma_gain_seed: deque[float] = deque(maxlen=2)
        self._rma_loss_seed: deque[float] = deque(maxlen=2)
        self._rma_gain: float | None = None
        self._rma_loss: float | None = None
        self._trend: int | None = None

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
            self._advance_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance_bar(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (
            (is_long or is_short) and self._stop_required(bar, 1 if is_long else -1)
        ):
            self._latch_exit()
            return
        if self._has_pending():
            return
        close = bar.close.as_double()

        if signals.long and self.config.allow_long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._submit_entry_order(OrderSide.BUY, close)
        elif signals.short and self.config.allow_short and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._submit_entry_order(OrderSide.SELL, close)

    def _advance_bar(self, bar: Bar) -> _Signals:
        return self._advance_values(
            open_px=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _advance_values(
        self,
        *,
        open_px: float,
        high: float,
        low: float,
        close: float,
    ) -> _Signals:
        """Advance indicator state and return executable signals for one bar."""
        del high, low  # The Pine signals use candle bodies, not wick extremes.
        fast_rsi = self._update_fast_rsi(close)
        self._closes.append(close)

        body_high = max(open_px, close)
        body_low = min(open_px, close)
        previous_body_high = self._previous_body_high
        previous_body_low = self._previous_body_low

        crypto_distance: float | None = None
        if len(self._closes) >= 10:
            moving_average = sum(list(self._closes)[-10:]) / 10.0
            crypto_distance = abs(close - moving_average)
            self._crypto_distances.append(crypto_distance)
        crypto_average = (
            sum(self._crypto_distances) / 100.0
            if len(self._crypto_distances) == 100
            else None
        )

        period = int(self.config.period)
        center: float | None = None
        upper_band: float | None = None
        lower_band: float | None = None
        if len(self._closes) >= period:
            window = list(self._closes)[-period:]
            center = (max(window) + min(window)) / 2.0
            self._distances.append(abs(close - center))
            if len(self._distances) == period:
                mean_distance = sum(self._distances) / period
                upper_band = center + mean_distance
                lower_band = center - mean_distance

        if upper_band is not None and lower_band is not None:
            if close < lower_band and body_high < upper_band:
                self._trend = -1
            elif close > upper_band and body_low > lower_band:
                self._trend = 1

        lower_body_break = (
            previous_body_low is not None and body_low < previous_body_low
        )
        upper_body_break = (
            previous_body_high is not None and body_high > previous_body_high
        )
        bullish_setup = (
            self._trend == 1
            and upper_band is not None
            and ((close < open_px or not self.config.use_color_bar) or close < upper_band)
            and (lower_body_break or not self.config.use_min_max)
        )
        bearish_setup = (
            self._trend == -1
            and lower_band is not None
            and ((close > open_px or not self.config.use_color_bar) or close > lower_band)
            and (upper_body_break or not self.config.use_min_max)
        )
        crypto_bottom = (
            self.config.use_crypto_bottom
            and crypto_distance is not None
            and crypto_average is not None
            and fast_rsi is not None
            and close < open_px
            and crypto_distance > crypto_average * 3.0
            and lower_body_break
            and fast_rsi < 10.0
        )
        rsi_bottom = (
            self.config.use_rsi and fast_rsi is not None and fast_rsi < 5.0
        )

        self._previous_body_high = body_high
        self._previous_body_low = body_low
        return _Signals(
            long=bullish_setup or crypto_bottom or rsi_bottom,
            short=bearish_setup,
            trend=self._trend,
            fast_rsi=fast_rsi,
        )

    def _update_fast_rsi(self, close: float) -> float | None:
        """Update Pine-compatible two-period RMA RSI and return its value."""
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._rma_gain is None or self._rma_loss is None:
            self._rma_gain_seed.append(gain)
            self._rma_loss_seed.append(loss)
            if len(self._rma_gain_seed) < 2:
                return None
            self._rma_gain = sum(self._rma_gain_seed) / 2.0
            self._rma_loss = sum(self._rma_loss_seed) / 2.0
        else:
            self._rma_gain = (self._rma_gain + gain) / 2.0
            self._rma_loss = (self._rma_loss + loss) / 2.0

        if self._rma_loss == 0.0:
            return 100.0
        if self._rma_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self._rma_gain / self._rma_loss)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._closes.clear()
        self._distances.clear()
        self._crypto_distances.clear()
        self._previous_close = None
        self._previous_body_high = None
        self._previous_body_low = None
        self._rma_gain_seed.clear()
        self._rma_loss_seed.clear()
        self._rma_gain = None
        self._rma_loss = None
        self._trend = None
        self._exit_pending = False
        self._deferred_entry = None
