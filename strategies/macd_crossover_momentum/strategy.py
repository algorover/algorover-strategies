from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class MacdCrossoverMomentumStrategyConfig(StrategyConfig, frozen=True):
    """Configure MACD crossover entries with fixed-price bracket exits."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    target_points: PositiveInt = 100
    stop_loss_points: PositiveInt = 50
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class _RollingSma:
    """Maintain a rolling arithmetic mean for EMA seeding."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0

    def update(self, value: float) -> float | None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.period:
            self.total -= self.values.popleft()
        if len(self.values) < self.period:
            return None
        return self.total / self.period

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _RollingEma:
    """Match Pine EMA initialization with a complete simple-mean seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed = _RollingSma(period)
        self.value: float | None = None
        self.alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = self.seed.update(value)
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.reset()
        self.value = None


class MacdCrossoverMomentumStrategy(Strategy):
    """Reverse on MACD signal crossings and protect positions with fixed points."""

    def __init__(self, config: MacdCrossoverMomentumStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")

        self.instrument: Instrument | None = None
        self.fast_ema = _RollingEma(config.fast_length)
        self.slow_ema = _RollingEma(config.slow_length)
        self.signal_ema = _RollingEma(config.signal_length)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self._take_profit_order = None
        self._stop_loss_order = None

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        current_direction = self._current_direction()
        self._ensure_exit_orders(current_direction)
        signal = self._update_indicators(bar.close.as_double())
        if signal == 0 or signal == current_direction:
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        self._cancel_exit_orders()
        raw_quantity = self.config.trade_size * (2.0 if current_direction != 0 else 1.0)
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        self._submit_market_order(side, raw_quantity)

    def _update_indicators(self, close: float) -> int:
        """Update MACD state and return the strict source crossing direction."""
        fast = self.fast_ema.update(close)
        slow = self.slow_ema.update(close)
        macd = None if fast is None or slow is None else fast - slow
        signal = None if macd is None else self.signal_ema.update(macd)
        result = self._signal_direction(
            previous_macd=self.previous_macd,
            previous_signal=self.previous_signal,
            current_macd=macd,
            current_signal=signal,
        )
        if macd is not None and signal is not None:
            self.previous_macd = macd
            self.previous_signal = signal
        return result

    @staticmethod
    def _signal_direction(
        *,
        previous_macd: float | None,
        previous_signal: float | None,
        current_macd: float | None,
        current_signal: float | None,
    ) -> int:
        """Return 1, -1, or 0 using Pine crossover and crossunder rules."""
        if None in (previous_macd, previous_signal, current_macd, current_signal):
            return 0
        assert previous_macd is not None
        assert previous_signal is not None
        assert current_macd is not None
        assert current_signal is not None
        if previous_macd <= previous_signal and current_macd > current_signal:
            return 1
        if previous_macd >= previous_signal and current_macd < current_signal:
            return -1
        return 0

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _ensure_exit_orders(self, direction: int) -> None:
        """Place fixed-point take-profit and stop-loss orders from average entry."""
        if direction == 0 or self.instrument is None:
            return
        if self._take_profit_order is not None or self._stop_loss_order is not None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return

        position = positions[0]
        if direction > 0:
            target_raw = position.avg_px_open + self.config.target_points
            stop_raw = position.avg_px_open - self.config.stop_loss_points
            side = OrderSide.SELL
        else:
            target_raw = position.avg_px_open - self.config.target_points
            stop_raw = position.avg_px_open + self.config.stop_loss_points
            side = OrderSide.BUY
        try:
            target_price = self.instrument.make_price(target_raw)
            stop_price = self.instrument.make_price(stop_raw)
        except ValueError:
            self.log.warning("Exit price is invalid for the instrument")
            return

        self._take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=position.quantity,
            price=target_price,
            reduce_only=True,
        )
        self._stop_loss_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=position.quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        self.submit_order(self._take_profit_order)
        self.submit_order(self._stop_loss_order)

    def _cancel_exit_orders(self) -> None:
        """Cancel both protective orders before a source-driven reversal."""
        if self._take_profit_order is not None:
            self.cancel_order(self._take_profit_order)
        if self._stop_loss_order is not None:
            self.cancel_order(self._stop_loss_order)
        self._take_profit_order = None
        self._stop_loss_order = None

    def _submit_market_order(self, side: OrderSide, raw_quantity: float) -> None:
        """Submit one fixed-size entry or a full fixed-size reversal."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity)
        except ValueError:
            self.log.warning(f"Order quantity is invalid for the instrument: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        """Cancel the sibling exit after either protective order fills."""
        if self._take_profit_order is not None and event.client_order_id == self._take_profit_order.client_order_id:
            if self._stop_loss_order is not None:
                self.cancel_order(self._stop_loss_order)
            self._take_profit_order = None
            self._stop_loss_order = None
        elif self._stop_loss_order is not None and event.client_order_id == self._stop_loss_order.client_order_id:
            if self._take_profit_order is not None:
                self.cancel_order(self._take_profit_order)
            self._take_profit_order = None
            self._stop_loss_order = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.previous_macd = None
        self.previous_signal = None
        self._take_profit_order = None
        self._stop_loss_order = None
