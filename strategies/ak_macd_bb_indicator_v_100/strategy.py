from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


_NANOSECONDS_PER_MINUTE = 60_000_000_000


def _is_45_minute_close(ts_event: int) -> bool:
    """Return whether a five-minute bar closes an epoch-aligned 45-minute bar."""
    return (ts_event // _NANOSECONDS_PER_MINUTE) % 45 == 0


class AkMacdBbIndicatorV100Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ AK MACD Bollinger breakout."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_period: PositiveInt = 10
    deviation: PositiveFloat = 1.0
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 2


class _MacdBollingerSignal:
    """Calculate Pine-style EMA MACD and population Bollinger bands."""

    def __init__(
        self,
        bb_period: int,
        deviation: float,
        fast_length: int,
        slow_length: int,
    ) -> None:
        self.bb_period = bb_period
        self.deviation = deviation
        self.fast_alpha = 2.0 / (fast_length + 1.0)
        self.slow_alpha = 2.0 / (slow_length + 1.0)
        self.fast_ema: float | None = None
        self.slow_ema: float | None = None
        self.macd_values: deque[float] = deque(maxlen=bb_period)
        self.macd = 0.0
        self.upper = 0.0
        self.lower = 0.0
        self.initialized = False

    def update(self, close: float) -> int:
        """Update state and return 1 for long, -1 for short, or 0 for neutral."""
        if self.fast_ema is None or self.slow_ema is None:
            self.fast_ema = close
            self.slow_ema = close
        else:
            self.fast_ema += self.fast_alpha * (close - self.fast_ema)
            self.slow_ema += self.slow_alpha * (close - self.slow_ema)

        self.macd = self.fast_ema - self.slow_ema
        self.macd_values.append(self.macd)
        if len(self.macd_values) < self.bb_period:
            return 0

        middle = sum(self.macd_values) / self.bb_period
        variance = sum((value - middle) ** 2 for value in self.macd_values) / self.bb_period
        width = sqrt(variance) * self.deviation
        self.upper = middle + width
        self.lower = middle - width
        self.initialized = True
        if self.macd > self.upper:
            return 1
        if self.macd < self.lower:
            return -1
        return 0

    def reset(self) -> None:
        """Clear all rolling state."""
        self.fast_ema = None
        self.slow_ema = None
        self.macd_values.clear()
        self.macd = 0.0
        self.upper = 0.0
        self.lower = 0.0
        self.initialized = False


class AkMacdBbIndicatorV100(Strategy):
    """Trade MACD breakouts above or below Bollinger bands on 45-minute bars.

    Neutral signals preserve the current position. An opposite signal closes
    the current position, then enters the requested side after the close event.
    The FMZ source defines no stop-loss or take-profit behavior.
    """

    def __init__(self, config: AkMacdBbIndicatorV100Config) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal = _MacdBollingerSignal(
            bb_period=config.bb_period,
            deviation=config.deviation,
            fast_length=config.fast_length,
            slow_length=config.slow_length,
        )
        self.pending_side: OrderSide | None = None
        self.last_close: float | None = None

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
        if (
            isinstance(data, Bar)
            and data.bar_type == self.config.bar_type
            and _is_45_minute_close(data.ts_event)
        ):
            self.signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if not _is_45_minute_close(bar.ts_event):
            return

        self.last_close = bar.close.as_double()
        direction = self.signal.update(self.last_close)
        if direction == 0 or self._has_active_orders():
            return

        if direction > 0:
            self._apply_signal(OrderSide.BUY)
        else:
            self._apply_signal(OrderSide.SELL)

    def _apply_signal(self, side: OrderSide) -> None:
        """Keep matching positions or reverse an opposing net position."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            self.pending_side = None
            return
        if is_long or is_short:
            self.pending_side = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self.pending_side = None
        self._enter(side)

    def on_position_closed(self, event) -> None:
        """Complete a reversal only after the prior net position is closed."""
        if event.instrument_id != self.config.instrument_id or self.pending_side is None:
            return
        if self._has_active_orders():
            return
        side = self.pending_side
        self.pending_side = None
        self._enter(side)

    def _has_active_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        if self.last_close is None:
            return
        quantity = self._position_quantity(self.last_close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ak-macd-bb-indicator-v-100", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="ak-macd-bb-indicator-v-100", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.pending_side = None
        self.last_close = None
        self.signal.reset()
