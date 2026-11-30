from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Macd:
    """Calculate the fixed 12/26/9 EMA MACD used by the source strategy."""

    def __init__(self) -> None:
        self.fast = ExponentialMovingAverage(12)
        self.slow = ExponentialMovingAverage(26)
        self.signal = ExponentialMovingAverage(9)
        self.line = 0.0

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

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class _WilderAtr:
    """Calculate PineScript-compatible ATR with an initial SMA and Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._previous_close: float | None = None
        self._seed_sum = 0.0
        self._count = 0

    def update_raw(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if not self.initialized:
            self._seed_sum += true_range
            self._count += 1
            if self._count == self.period:
                self.value = self._seed_sum / self.period
                self.initialized = True
            return
        self.value = ((self.period - 1) * self.value + true_range) / self.period

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._previous_close = None
        self._seed_sum = 0.0
        self._count = 0


def fmz_action(
    *,
    close: float,
    fast_ema: float,
    slow_ema: float,
    macd: float,
    signal: float,
    atr: float,
    stop_multiplier: float,
    profit_target_multiplier: float,
    position: str,
) -> str | None:
    """Return the order action produced by the source bar formulas.

    The source recalculates stop and target levels from the same closing price
    used to test them. Consequently, positive ATR values cannot trigger either
    exit. A zero ATR does trigger the inclusive profit-target comparisons.
    """
    long_stop = close - stop_multiplier * atr
    short_stop = close + stop_multiplier * atr
    long_profit_target = close + profit_target_multiplier * atr
    short_profit_target = close - profit_target_multiplier * atr

    long_condition = close > fast_ema > slow_ema and macd > signal and close > long_stop
    short_condition = close < fast_ema < slow_ema and macd < signal and close < short_stop
    long_exit = close >= long_profit_target or close < long_stop
    short_exit = close <= short_profit_target or close > short_stop

    if long_condition and position != "LONG":
        return "ENTER_LONG"
    if short_condition and position != "SHORT":
        return "ENTER_SHORT"
    if position == "LONG" and long_exit:
        return "EXIT_LONG"
    if position == "SHORT" and short_exit:
        return "EXIT_SHORT"
    return None


class DynamicDualEmaTrailingStopConfig(StrategyConfig, frozen=True):
    """Configuration for the dynamic dual-EMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 60
    slow_ema_period: PositiveInt = 90
    atr_period: PositiveInt = 24
    stop_multiplier: PositiveFloat = 4.0
    profit_target_multiplier: PositiveFloat = 2.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 120


class DynamicDualEmaTrailingStop(Strategy):
    """Bar-based migration of FMZ strategy 439875."""

    def __init__(self, config: DynamicDualEmaTrailingStopConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("Fast EMA period must be less than slow EMA period")
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.atr = _WilderAtr(config.atr_period)
        self.macd = _Macd()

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
        self.macd.update_raw(close)
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        if not (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and self.macd.initialized
            and self.atr.initialized
        ):
            return
        if not trade or self._has_pending_orders():
            return

        position = self._position()
        action = fmz_action(
            close=close,
            fast_ema=self.fast_ema.value,
            slow_ema=self.slow_ema.value,
            macd=self.macd.line,
            signal=self.macd.signal.value,
            atr=self.atr.value,
            stop_multiplier=self.config.stop_multiplier,
            profit_target_multiplier=self.config.profit_target_multiplier,
            position=position,
        )
        if action == "ENTER_LONG":
            self._submit_entry(OrderSide.BUY, reversing=position == "SHORT")
        elif action == "ENTER_SHORT":
            self._submit_entry(OrderSide.SELL, reversing=position == "LONG")
        elif action in {"EXIT_LONG", "EXIT_SHORT"}:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, *, reversing: bool) -> None:
        """Submit one fixed unit, or two units when reversing a one-unit position."""
        assert self.instrument is not None
        raw_quantity = self.config.order_quantity * (2.0 if reversing else 1.0)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.atr.reset()
        self.macd.reset()
