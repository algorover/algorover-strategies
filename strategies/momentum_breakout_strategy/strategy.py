from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


def crossed_above(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def entry_signal(
    previous_fast_ema: float,
    previous_slow_ema: float,
    fast_ema: float,
    slow_ema: float,
    previous_macd_delta: float,
    macd_delta: float,
    open_price: float,
    close_price: float,
    gain_pct: float,
    is_flat: bool,
) -> bool:
    """Return the combined long-entry signal from the three FMZ entry rules."""
    if not is_flat:
        return False
    ema_cross = crossed_above(previous_fast_ema, previous_slow_ema, fast_ema, slow_ema)
    macd_cross = crossed_above(previous_macd_delta, 0.0, macd_delta, 0.0)
    pump = close_price > open_price * (1.0 + gain_pct / 100.0)
    return ema_cross or macd_cross or pump


def exit_levels(entry_price: float, stop_loss_pct: float, take_profit_pct: float) -> tuple[float, float]:
    """Return stop-loss and take-profit prices derived from an entry fill."""
    return (
        entry_price * (1.0 - stop_loss_pct / 100.0),
        entry_price * (1.0 + take_profit_pct / 100.0),
    )


class _MacdDelta:
    """Calculate the PineScript MACD line, signal EMA, and delta."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self.delta = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)
        if self.signal.initialized:
            self.delta = self.line - self.signal.value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0
        self.delta = 0.0


class MomentumBreakoutStrategyConfig(StrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily long-only momentum breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 12
    base_length: PositiveInt = 50
    macd_signal_length: PositiveInt = 9
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    gain_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 45.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 50
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class MomentumBreakoutStrategy(Strategy):
    """Bar-based migration of FMZ strategy 439229."""

    def __init__(self, config: MomentumBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than MACD slow length")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_length)
        self.slow_ema = ExponentialMovingAverage(config.slow_length)
        self.base_ema = ExponentialMovingAverage(config.base_length)
        self.macd = _MacdDelta(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.previous_fast_ema: float | None = None
        self.previous_slow_ema: float | None = None
        self.previous_macd_delta: float | None = None
        self.entry_order: Order | None = None
        self.take_profit_order: Order | None = None
        self.stop_loss_order: Order | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.base_ema.update_raw(close)
        self.macd.update_raw(close)
        if not self._indicators_initialized():
            return

        fast_ema = self.fast_ema.value
        slow_ema = self.slow_ema.value
        macd_delta = self.macd.delta
        previous_fast_ema = self.previous_fast_ema
        previous_slow_ema = self.previous_slow_ema
        previous_macd_delta = self.previous_macd_delta
        self.previous_fast_ema = fast_ema
        self.previous_slow_ema = slow_ema
        self.previous_macd_delta = macd_delta
        if (
            not trade
            or previous_fast_ema is None
            or previous_slow_ema is None
            or previous_macd_delta is None
            or self._has_pending_orders()
        ):
            return

        should_enter = entry_signal(
            previous_fast_ema,
            previous_slow_ema,
            fast_ema,
            slow_ema,
            previous_macd_delta,
            macd_delta,
            bar.open.as_double(),
            close,
            self.config.gain_pct,
            is_flat=not self.portfolio.is_net_long(self.config.instrument_id),
        )
        if should_enter:
            self._enter_long(close)

    def _indicators_initialized(self) -> bool:
        return (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and self.base_ema.initialized
            and self.macd.initialized
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, reference_price: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
            stop_price, take_price = exit_levels(
                reference_price,
                self.config.stop_loss_pct,
                self.config.take_profit_pct,
            )
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                tp_price=self.instrument.make_price(take_price),
                sl_trigger_price=self.instrument.make_price(stop_price),
                tp_post_only=False,
            )
        except ValueError as exc:
            self.log.warning(f"Unable to create entry bracket: {exc}")
            return

        self.entry_order = order_list.orders[0]
        self.take_profit_order = next(
            order for order in order_list.orders[1:] if "TAKE_PROFIT" in (order.tags or [])
        )
        self.stop_loss_order = next(
            order for order in order_list.orders[1:] if "STOP_LOSS" in (order.tags or [])
        )

    def on_order_filled(self, event: OrderFilled) -> None:
        if self.entry_order is None or event.client_order_id != self.entry_order.client_order_id:
            return
        if self.instrument is None or self.take_profit_order is None or self.stop_loss_order is None:
            return

        stop_price, take_price = exit_levels(
            event.last_px.as_double(),
            self.config.stop_loss_pct,
            self.config.take_profit_pct,
        )
        adjusted_take_price = self.instrument.make_price(take_price)
        adjusted_stop_price = self.instrument.make_price(stop_price)
        if self.take_profit_order.price != adjusted_take_price:
            self.modify_order(self.take_profit_order, price=adjusted_take_price)
        if self.stop_loss_order.trigger_price != adjusted_stop_price:
            self.modify_order(self.stop_loss_order, trigger_price=adjusted_stop_price)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.base_ema.reset()
        self.macd.reset()
        self.previous_fast_ema = None
        self.previous_slow_ema = None
        self.previous_macd_delta = None
        self.entry_order = None
        self.take_profit_order = None
        self.stop_loss_order = None
