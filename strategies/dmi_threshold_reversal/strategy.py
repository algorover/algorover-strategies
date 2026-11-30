from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderRma:
    """Calculate Pine Script's RMA from completed observations."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the RMA once its seed is complete."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineDmi:
    """Maintain the DMI values calculated by the source Pine Script."""

    def __init__(self, di_period: int, adx_period: int) -> None:
        self.true_range = WilderRma(di_period)
        self.plus_movement = WilderRma(di_period)
        self.minus_movement = WilderRma(di_period)
        self.adx = WilderRma(adx_period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float | None] | None:
        """Return ``(plus_di, minus_di, adx)`` when both DI values are ready."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            up = high - self.previous_high  # type: ignore[operator]
            down = self.previous_low - low  # type: ignore[operator]
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        denominator = smoothed_range if smoothed_range != 0.0 else 1.0
        plus_di = 100.0 * smoothed_plus / denominator
        minus_di = 100.0 * smoothed_minus / denominator
        directional_sum = plus_di + minus_di
        dx_denominator = directional_sum if directional_sum != 0.0 else 1.0
        adx = self.adx.update(100.0 * abs(plus_di - minus_di) / dx_denominator)
        return plus_di, minus_di, adx


class DmiSignalEngine:
    """Evaluate the source strategy's strict contrarian DMI thresholds."""

    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self.dmi = PineDmi(di_length, adx_smoothing)

    def update(self, high: float, low: float, close: float) -> str | None:
        """Return the source entry direction for one completed bar, if any."""
        values = self.dmi.update(high, low, close)
        if values is None:
            return None
        plus_di, minus_di, _ = values
        if plus_di < 10.0 and minus_di > 40.0:
            return "LONG"
        if plus_di > 40.0 and minus_di < 10.0:
            return "SHORT"
        return None


STRATEGY_SLUG = "dmi-threshold-reversal"
MIN_STOP_LOSS_PCT = 0.1


def stop_loss_hit(side: str, average_price: float, close: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar close breached the percent stop from the fill price."""
    if side == "LONG":
        return close <= average_price * (1.0 - stop_loss_pct / 100.0)
    return close >= average_price * (1.0 + stop_loss_pct / 100.0)


class DmiThresholdReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 426579 DMI threshold reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_smoothing: PositiveInt = 11
    di_length: PositiveInt = 11
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00077
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.001


class DmiThresholdReversal(Strategy):
    """Bar-based migration of FMZ strategy 426579 with managed sizing."""

    def __init__(self, config: DmiThresholdReversalConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60:
            raise ValueError("bar_type must use the source one-minute timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed one position")
        if not MIN_STOP_LOSS_PCT <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = DmiSignalEngine(config.di_length, config.adx_smoothing)
        self._exit_pending = False
        self._pending_entry: str | None = None
        self._last_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        direction = self._update_signal(bar)
        close = bar.close.as_double()
        self._last_price = close
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._stop_loss_required(close, is_long, is_short):
            self._run_risk_exit(is_long, is_short)
            return
        if self._has_pending_orders():
            return
        if direction is None:
            # A deferred reversal re-enters once the old position is actually flat.
            direction = self._pending_entry
            if direction is None:
                return
        if (direction == "LONG" and is_long) or (direction == "SHORT" and is_short):
            self._pending_entry = None
            return
        if is_long or is_short:
            # Close reduce-only first; the opposite entry is sized only once flat.
            self._pending_entry = direction
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_entry = None
        self._submit_entry(direction, close)

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._enter_deferred_reversal()

    def _enter_deferred_reversal(self) -> None:
        """Open the reversal leg once the old position closed and nothing is pending."""
        direction = self._pending_entry
        if direction is None or self._exit_pending or self._last_price is None:
            return
        if self.instrument is None or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self._has_pending_orders():
            return
        self._pending_entry = None
        self._submit_entry(direction, self._last_price)

    def _run_risk_exit(self, is_long: bool, is_short: bool) -> None:
        """Latch the risk exit: cancel orders and close until flat with nothing pending."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if self._has_pending_orders():
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        else:
            self._exit_pending = False

    def _stop_loss_required(self, close: float, is_long: bool, is_short: bool) -> bool:
        """Check the percent stop against the actual average fill of the open position."""
        if not is_long and not is_short:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return True
        average_price = float(positions[0].avg_px_open)
        side = "LONG" if is_long else "SHORT"
        return stop_loss_hit(side, average_price, close, float(self.config.stop_loss_pct))

    def _update_signal(self, bar: Bar) -> str | None:
        """Update DMI from one completed source bar and return its direction."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, direction: str, price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_entry = None
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = DmiSignalEngine(self.config.di_length, self.config.adx_smoothing)
        self._exit_pending = False
        self._pending_entry = None
        self._last_price = None
