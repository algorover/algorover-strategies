from __future__ import annotations

from datetime import timedelta
from typing import NamedTuple

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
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


class _BarState(NamedTuple):
    """Store source OHLC values and initialized Bollinger bands for one bar."""

    open: float
    high: float
    low: float
    close: float
    upper: float
    lower: float


class BollingerBandsKLineCombinedStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configure the three-minute FMZ Bollinger and candlestick strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    trade_size: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 12.0
    max_hold_bars: PositiveInt = 168
    shadow_percent: PositiveFloat = 75.0
    long_exit_factor: PositiveFloat = 0.9985
    short_exit_factor: PositiveFloat = 1.0015
    exit_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class BollingerBandsKLineCombinedStrategy(Strategy):
    """Port FMZ strategy 438796 without correcting its asymmetric short rule."""

    def __init__(self, config: BollingerBandsKLineCombinedStrategyConfig) -> None:
        super().__init__(config)
        if config.exit_percent > 100.0:
            raise ValueError("exit_percent must be at most 100")
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._previous: _BarState | None = None
        self._bars_in_position = 0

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous = self._update_state(bar)
        if previous is None or not self.bollinger.initialized or self._has_pending_orders():
            return

        current = self._previous
        assert current is not None
        direction = self._current_direction()
        if direction != 0:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                stopped = (direction > 0 and current.close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)) or (
                    direction < 0 and current.close >= entry * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
        else:
            self._bars_in_position = 0
        long_exit, short_exit = self._exit_signals(
            previous,
            current,
            long_factor=self.config.long_exit_factor,
            short_factor=self.config.short_exit_factor,
        )
        if (direction == 1 and long_exit) or (direction == -1 and short_exit):
            self._submit_partial_exit(direction)
            return

        long_entry, short_entry = self._entry_signals(
            previous,
            current,
            shadow_percent=self.config.shadow_percent,
        )
        # Pine evaluates the short block after the long block, so a collision
        # keeps the later short direction while retaining both source formulas.
        target = -1 if short_entry else 1 if long_entry else 0
        if target == 0 or target == direction:
            return
        trigger = previous.low if target == 1 else previous.high
        self._submit_stop_entry(target, direction, trigger)

    def _update_state(self, bar: Bar) -> _BarState | None:
        """Update the indicator and return the prior initialized bar state."""
        previous = self._previous
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        if self.bollinger.initialized:
            self._previous = _BarState(
                open=open_price,
                high=high,
                low=low,
                close=close,
                upper=self.bollinger.upper,
                lower=self.bollinger.lower,
            )
        return previous

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already has an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    @staticmethod
    def _crossed(value_previous: float, reference_previous: float, value: float, reference: float) -> bool:
        """Match Pine ``cross`` in either direction with prior equality allowed."""
        crossed_above = value > reference and value_previous <= reference_previous
        crossed_below = value < reference and value_previous >= reference_previous
        return crossed_above or crossed_below

    @staticmethod
    def _crossed_below(value_previous: float, reference_previous: float, value: float, reference: float) -> bool:
        """Match Pine ``crossunder`` with prior equality allowed."""
        return value < reference and value_previous >= reference_previous

    @staticmethod
    def _bullish_engulfing(previous: _BarState, current: _BarState) -> bool:
        """Return the exact three-comparison bullish engulfing source pattern."""
        return (
            current.open <= previous.close
            and current.open < previous.open
            and current.close > previous.open
        )

    @staticmethod
    def _long_upper_shadow(bar: _BarState, shadow_percent: float) -> bool:
        """Return whether the upper shadow exceeds the source range fraction."""
        body_high = max(bar.close, bar.open)
        return bar.high - body_high > (bar.high - bar.low) * shadow_percent / 100.0

    @staticmethod
    def _long_lower_shadow(bar: _BarState, shadow_percent: float) -> bool:
        """Return whether the lower shadow exceeds the source range fraction."""
        body_low = min(bar.close, bar.open)
        return body_low - bar.low > (bar.high - bar.low) * shadow_percent / 100.0

    @classmethod
    def _entry_signals(
        cls,
        previous: _BarState,
        current: _BarState,
        *,
        shadow_percent: float,
    ) -> tuple[bool, bool]:
        """Return ``(long_entry, short_entry)`` using the unmodified Pine rules."""
        bullish = cls._bullish_engulfing(previous, current)
        long_pattern = bullish or cls._long_lower_shadow(current, shadow_percent)
        short_pattern = (not bullish) or cls._long_upper_shadow(current, shadow_percent)
        long_entry = long_pattern and cls._crossed(
            previous.low,
            previous.lower,
            current.low,
            current.lower,
        )
        short_entry = short_pattern and cls._crossed(
            previous.close,
            previous.upper,
            current.close,
            current.upper,
        )
        return long_entry, short_entry

    @classmethod
    def _exit_signals(
        cls,
        previous: _BarState,
        current: _BarState,
        *,
        long_factor: float,
        short_factor: float,
    ) -> tuple[bool, bool]:
        """Return the long and short one-percent close conditions."""
        long_exit = cls._crossed_below(
            previous.close,
            previous.upper * long_factor,
            current.close,
            current.upper * long_factor,
        )
        short_exit = cls._crossed_below(
            previous.lower * short_factor,
            previous.close,
            current.lower * short_factor,
            current.close,
        )
        return long_exit, short_exit

    def _submit_stop_entry(self, target: int, current: int, raw_trigger: float) -> None:
        """Submit the source stop entry, doubling quantity only for reversal."""
        assert self.instrument is not None
        size_multiplier = self.config.trade_size * (2.0 if current == -target else 1.0)
        quantity = self._position_quantity(raw_trigger, size_multiplier)
        if quantity is None:
            return
        try:
            trigger_price = self.instrument.make_price(raw_trigger)
        except ValueError:
            self.log.warning("Entry stop parameters violate instrument precision")
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=False,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float, size_multiplier: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(size_multiplier),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw:self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-and-k-line-combined-strategy", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-bands-and-k-line-combined-strategy", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                     "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                     "actual_notional":minimums.actual_notional})
        return quantity

    def _submit_partial_exit(self, direction: int) -> None:
        """Reduce the current strategy position by the source one-percent size."""
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        raw_quantity = abs(float(positions[0].quantity)) * self.config.exit_percent / 100.0
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Partial exit quantity violates instrument precision")
            return
        if float(quantity) <= 0.0:
            self.log.warning("Partial exit quantity rounds to zero")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if direction == 1 else OrderSide.BUY,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._previous = None
        self._bars_in_position = 0
