from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone
from decimal import Decimal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TrailingOffsetType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def trend_momentum_signal(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    close: float,
    ema: float,
    rsi: float,
    vwap: float,
    rsi_overbought: float,
    rsi_oversold: float,
    position: str,
) -> str | None:
    """Return the single position action implied by the FMZ rules."""
    crossed_up = crossover(previous_macd, previous_signal, macd, signal)
    crossed_down = crossunder(previous_macd, previous_signal, macd, signal)
    long_entry = crossed_up and close > ema and rsi < rsi_overbought and close > vwap
    short_entry = crossed_down and close < ema and rsi > rsi_oversold and close < vwap

    if long_entry and position != "LONG":
        return "ENTER_LONG"
    if short_entry and position != "SHORT":
        return "ENTER_SHORT"
    if position == "LONG" and (crossed_down or close < ema):
        return "EXIT_LONG"
    if position == "SHORT" and (crossed_up or close > ema):
        return "EXIT_SHORT"
    return None


class _Macd:
    """Calculate MACD from the same verified EMA primitive used by peer strategies."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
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


class _WilderRsi:
    """Calculate RSI with Wilder smoothing and an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
            self.initialized = True
        else:
            self.average_gain = ((self.average_gain * (self.period - 1)) + gain) / self.period
            self.average_loss = ((self.average_loss * (self.period - 1)) + loss) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - (100.0 / (1.0 + relative_strength))

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False


class _DailyVwap:
    """Calculate source-price VWAP and reset it at each UTC trading day."""

    def __init__(self) -> None:
        self.session_date = None
        self.price_volume = 0.0
        self.volume = 0.0
        self.value = 0.0

    def update_raw(self, close: float, volume: float, ts_event: int) -> None:
        session_date = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).date()
        if session_date != self.session_date:
            self.session_date = session_date
            self.price_volume = 0.0
            self.volume = 0.0
        self.price_volume += close * volume
        self.volume += volume
        if self.volume > 0.0:
            self.value = self.price_volume / self.volume
        else:
            self.value = close

    def reset(self) -> None:
        self.session_date = None
        self.price_volume = 0.0
        self.volume = 0.0
        self.value = 0.0


class DynamicTrendMomentumConfig(StrategyConfig, frozen=True):
    """Configuration for the dynamic trend momentum strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    macd_short: PositiveInt = 12
    macd_long: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    risk_percentage: PositiveFloat = 1.0
    trail_offset_ticks: PositiveFloat = 0.5
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 9


class DynamicTrendMomentum(Strategy):
    """Bar-based migration of FMZ strategy 452276."""

    def __init__(self, config: DynamicTrendMomentumConfig) -> None:
        super().__init__(config)
        if config.macd_short >= config.macd_long:
            raise ValueError("MACD short period must be less than long period")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("RSI oversold level must be less than overbought level")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.macd = _Macd(config.macd_short, config.macd_long, config.macd_signal)
        self.rsi = _WilderRsi(config.rsi_length)
        self.vwap = _DailyVwap()
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.trailing_order = None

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
        self.ema.update_raw(close)
        self.macd.update_raw(close)
        self.rsi.update_raw(close)
        self.vwap.update_raw(close, bar.volume.as_double(), bar.ts_event)
        if not (self.ema.initialized and self.macd.initialized and self.rsi.initialized):
            return

        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or previous_macd is None or previous_signal is None:
            return
        if self._has_pending_non_trailing_orders():
            return

        position = self._position()
        action = trend_momentum_signal(
            previous_macd,
            previous_signal,
            macd,
            signal,
            close,
            self.ema.value,
            self.rsi.value,
            self.vwap.value,
            self.config.rsi_overbought,
            self.config.rsi_oversold,
            position,
        )
        if action == "ENTER_LONG":
            self._cancel_trailing_order()
            self._enter(OrderSide.BUY, reverse=position == "SHORT")
        elif action == "ENTER_SHORT":
            self._cancel_trailing_order()
            self._enter(OrderSide.SELL, reverse=position == "LONG")
        elif action in {"EXIT_LONG", "EXIT_SHORT"}:
            self._cancel_trailing_order()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif position != "FLAT":
            self._ensure_trailing_order(position, close)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_non_trailing_orders(self) -> bool:
        trailing_id = None if self.trailing_order is None else self.trailing_order.client_order_id
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) + self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(order.client_order_id != trailing_id for order in orders)

    def _enter(self, side: OrderSide, *, reverse: bool) -> None:
        assert self.instrument is not None
        # The FMZ source calculates risk-based sizing but submits a fixed quantity of one.
        raw_quantity = self.config.order_quantity * (2.0 if reverse else 1.0)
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

    def _ensure_trailing_order(self, position: str, close: float) -> None:
        assert self.instrument is not None
        if self.trailing_order is not None and not self.trailing_order.is_closed:
            return
        side = OrderSide.SELL if position == "LONG" else OrderSide.BUY
        quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
        self.trailing_order = self.order_factory.trailing_stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trailing_offset=Decimal(str(self.config.trail_offset_ticks)),
            activation_price=self.instrument.make_price(close),
            trailing_offset_type=TrailingOffsetType.TICKS,
            reduce_only=True,
        )
        self.submit_order(self.trailing_order)

    def _cancel_trailing_order(self) -> None:
        if self.trailing_order is not None and not self.trailing_order.is_closed:
            self.cancel_order(self.trailing_order)
        self.trailing_order = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.macd.reset()
        self.rsi.reset()
        self.vwap.reset()
        self.previous_macd = None
        self.previous_signal = None
        self.trailing_order = None
