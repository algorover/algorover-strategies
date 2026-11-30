from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


class WilderAtr:
    """Calculate Pine-compatible ATR with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


def crossed_above(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return Pine crossover semantics for two moving averages."""
    return previous_fast <= previous_slow and fast > slow


def crossed_below(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return Pine crossunder semantics for two moving averages."""
    return previous_fast >= previous_slow and fast < slow


def entry_signals(
    *,
    cross_up: bool,
    cross_down: bool,
    rsi: float,
    volume: float,
    atr: float | None,
    use_volume_filter: bool,
    volume_threshold: float,
    use_volatility_filter: bool,
    volatility_threshold: float,
) -> tuple[bool, bool]:
    """Return long and short signals in source evaluation order."""
    filters_pass = (not use_volume_filter or volume > volume_threshold) and (
        not use_volatility_filter
        or (atr is not None and atr > volatility_threshold)
    )
    return cross_up and rsi < 50.0 and filters_pass, cross_down and rsi > 50.0 and filters_pass


def reverse_exit_signal(*, side: PositionSide, cross_up: bool, cross_down: bool, rsi: float) -> bool:
    """Return the source close condition for an existing position."""
    if side == 1:
        return cross_down or rsi > 50.0
    if side == -1:
        return cross_up or rsi < 50.0
    return False


def protective_prices(
    *,
    side: PositionSide,
    signal_close: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[float, float]:
    """Return stop and target prices anchored to the source signal close."""
    if side == 1:
        return (
            signal_close * (1.0 - stop_loss_percent / 100.0),
            signal_close * (1.0 + take_profit_percent / 100.0),
        )
    if side == -1:
        return (
            signal_close * (1.0 + stop_loss_percent / 100.0),
            signal_close * (1.0 - take_profit_percent / 100.0),
        )
    raise ValueError("side must be long or short")


def protective_exit_touched(
    *,
    side: PositionSide,
    high: float,
    low: float,
    stop_price: float | None,
    target_price: float | None,
) -> bool:
    """Return whether a bar reached either active protective price."""
    if stop_price is None or target_price is None:
        return False
    if side == 1:
        return low <= stop_price or high >= target_price
    if side == -1:
        return high >= stop_price or low <= target_price
    return False


class RsiMaSynergyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable defaults from FMZ 478749."""

    instrument_id: InstrumentId
    bar_type: BarType
    length_rsi: PositiveInt = 14
    fast_ma_length: PositiveInt = 9
    slow_ma_length: PositiveInt = 21
    use_stop_loss_take_profit: bool = True
    stop_loss_percent: PositiveFloat = 2.0
    take_profit_percent: PositiveFloat = 4.0
    use_volume_filter: bool = False
    volume_threshold: PositiveFloat = 50000.0
    use_volatility_filter: bool = False
    atr_length: PositiveInt = 14
    volatility_threshold: PositiveFloat = 1.5
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 45
    trade_start_ns: PositiveInt = 1


class RsiMaSynergyStrategy(Strategy):
    """Trade daily RSI-confirmed moving-average crossovers with source exits."""

    def __init__(self, config: RsiMaSynergyConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.length_rsi, ma_type=MovingAverageType.WILDER)
        self.atr = WilderAtr(config.atr_length)
        self._fast_closes: deque[float] = deque(maxlen=config.fast_ma_length)
        self._slow_closes: deque[float] = deque(maxlen=config.slow_ma_length)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        current_side = self._current_side()

        if allow_orders and protective_exit_touched(
            side=current_side,
            high=high,
            low=low,
            stop_price=self._stop_price,
            target_price=self._target_price,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_protection()
            current_side = 0

        self.rsi.update_raw(close)
        self.atr.update(high, low, close)
        self._fast_closes.append(close)
        self._slow_closes.append(close)
        fast = (
            sum(self._fast_closes) / self.config.fast_ma_length
            if len(self._fast_closes) == self.config.fast_ma_length
            else None
        )
        slow = (
            sum(self._slow_closes) / self.config.slow_ma_length
            if len(self._slow_closes) == self.config.slow_ma_length
            else None
        )

        if (
            allow_orders
            and fast is not None
            and slow is not None
            and self._previous_fast is not None
            and self._previous_slow is not None
            and self.rsi.initialized
        ):
            cross_up = crossed_above(self._previous_fast, self._previous_slow, fast, slow)
            cross_down = crossed_below(self._previous_fast, self._previous_slow, fast, slow)
            rsi = self.rsi.value * 100.0
            long_signal, short_signal = entry_signals(
                cross_up=cross_up,
                cross_down=cross_down,
                rsi=rsi,
                volume=volume,
                atr=self.atr.value,
                use_volume_filter=self.config.use_volume_filter,
                volume_threshold=self.config.volume_threshold,
                use_volatility_filter=self.config.use_volatility_filter,
                volatility_threshold=self.config.volatility_threshold,
            )
            entry_side: PositionSide = 1 if long_signal else -1 if short_signal else 0
            if entry_side != 0 and entry_side != current_side:
                self._submit_market_target(entry_side)
                self._set_protection(entry_side, close)
            elif reverse_exit_signal(
                side=current_side,
                cross_up=cross_up,
                cross_down=cross_down,
                rsi=rsi,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_protection()

        self._previous_fast = fast
        self._previous_slow = slow

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_market_target(self, target: PositionSide) -> None:
        """Submit a source-sized entry or reversal without pyramiding."""
        assert self.instrument is not None
        raw_quantity = float(self.config.quantity)
        current_side = self._current_side()
        if current_side != 0 and current_side != target:
            raw_quantity += self._open_quantity()
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Quantity violates instrument precision")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _set_protection(self, side: PositionSide, signal_close: float) -> None:
        if not self.config.use_stop_loss_take_profit:
            self._clear_protection()
            return
        self._stop_price, self._target_price = protective_prices(
            side=side,
            signal_close=signal_close,
            stop_loss_percent=self.config.stop_loss_percent,
            take_profit_percent=self.config.take_profit_percent,
        )

    def _clear_protection(self) -> None:
        self._stop_price = None
        self._target_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.atr.reset()
        self._fast_closes.clear()
        self._slow_closes.clear()
        self._previous_fast = None
        self._previous_slow = None
        self._clear_protection()
