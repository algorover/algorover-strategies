from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def channel_action(
    *,
    high: float,
    low: float,
    close: float,
    upper_band: float,
    lower_band: float,
    entry_high: float,
    entry_low: float,
    position_high: float,
    position_low: float,
    rolling_high: float,
    rolling_low: float,
    entry_price: float,
    is_long: bool,
    is_short: bool,
    channel_multiplier: float,
    stop_loss_pct: float,
) -> str | None:
    """Return the FMZ rule action for one completed bar.

    Entry breakouts have priority because they appear before exits in the
    source. An opposite breakout reverses an existing position.
    """
    if high >= entry_high and not is_long:
        return "reverse_long" if is_short else "enter_long"
    if low <= entry_low and not is_short:
        return "reverse_short" if is_long else "enter_short"
    if entry_price <= 0.0:
        return None

    stop_ratio = stop_loss_pct / 100.0
    activation_ratio = channel_multiplier * stop_ratio
    if is_long:
        activated = position_high >= entry_price * (1.0 + activation_ratio)
        floating_exit = high >= rolling_high or close <= upper_band
        if (activated and floating_exit) or close <= entry_price * (1.0 - stop_ratio):
            return "exit"
    elif is_short:
        activated = position_low <= entry_price * (1.0 - activation_ratio)
        floating_exit = low <= rolling_low or close >= lower_band
        if (activated and floating_exit) or close >= entry_price * (1.0 + stop_ratio):
            return "exit"
    return None


class AtrVolatilityChannelConfig(ManagedStrategyConfig, frozen=True):
    """ATR volatility channel configuration matching the FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 200
    channel_multiplier: PositiveFloat = 4.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 34


class AtrVolatilityChannel(Strategy):
    """Trade rolling breakouts with an ATR channel and FMZ-style exits."""

    def __init__(self, config: AtrVolatilityChannelConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")

        required_bars = config.atr_period * int(config.channel_multiplier)
        required = config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

        self.instrument: Instrument | None = None
        self._bars: deque[tuple[float, float, float]] = deque(maxlen=required_bars)
        self._true_ranges: deque[float] = deque(maxlen=config.atr_period)
        self._previous_close: float | None = None
        self._position_high = 0.0
        self._position_low = 0.0
        self._entry_reference = 0.0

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
            self._update_history(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_history(bar)
        if len(self._bars) < self.config.atr_period or len(self._true_ranges) < self.config.atr_period:
            return
        if self._has_pending_orders():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        period_bars = list(self._bars)[-self.config.atr_period :]
        entry_high = max(item[0] for item in period_bars)
        entry_low = min(item[1] for item in period_bars)
        moving_average = sum(item[2] for item in period_bars) / self.config.atr_period
        atr = sum(self._true_ranges) / self.config.atr_period
        multiplier = float(self.config.channel_multiplier)
        upper_band = moving_average + multiplier * atr
        lower_band = moving_average - multiplier * atr
        rolling_high = max(item[0] for item in self._bars)
        rolling_low = min(item[1] for item in self._bars)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if self._position_high == 0.0:
                self._position_high = high
                self._position_low = low
            else:
                self._position_high = max(self._position_high, high)
                self._position_low = min(self._position_low, low)
        else:
            self._reset_position_state()

        action = channel_action(
            high=high,
            low=low,
            close=close,
            upper_band=upper_band,
            lower_band=lower_band,
            entry_high=entry_high,
            entry_low=entry_low,
            position_high=self._position_high,
            position_low=self._position_low,
            rolling_high=rolling_high,
            rolling_low=rolling_low,
            entry_price=self._average_entry_price() or self._entry_reference,
            is_long=is_long,
            is_short=is_short,
            channel_multiplier=multiplier,
            stop_loss_pct=float(self.config.stop_loss_pct),
        )
        if action == "exit":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_position_state()
        elif action == "enter_long":
            self._enter(OrderSide.BUY, close, high, low)
        elif action == "enter_short":
            self._enter(OrderSide.SELL, close, high, low)
        elif action == "reverse_long":
            self._reverse(OrderSide.BUY, close, high, low)
        elif action == "reverse_short":
            self._reverse(OrderSide.SELL, close, high, low)

    def _update_history(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._previous_close is not None:
            true_range = max(
                high - low,
                abs(self._previous_close - high),
                abs(self._previous_close - low),
            )
            self._true_ranges.append(true_range)
        self._bars.append((high, low, close))
        self._previous_close = close

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _enter(self, side: OrderSide, price: float, high: float, low: float) -> None:
        quantity = self._target_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_reference = price
        self._position_high = high
        self._position_low = low
        self.submit_order(order)

    def _reverse(self, side: OrderSide, price: float, high: float, low: float) -> None:
        quantity = self._target_quantity(price)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if quantity is None or not positions:
            return
        total = quantity.as_double() + positions[0].quantity.as_double()
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=self.instrument.make_qty(total),
        )
        self._entry_reference = price
        self._position_high = high
        self._position_low = low
        self.submit_order(order)

    def _target_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError): emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def _reset_position_state(self) -> None:
        self._position_high = 0.0
        self._position_low = 0.0
        self._entry_reference = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._bars.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._reset_position_state()
