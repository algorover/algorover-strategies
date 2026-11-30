from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import (
    ExponentialMovingAverage,
    HullMovingAverage,
    SimpleMovingAverage,
    WeightedMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot

_MA_LENGTHS = (5, 10, 20, 30, 50, 100, 200)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Rma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._count = 0
        self._sum = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, src: float) -> None:
        self._count += 1
        if self._count < self._length:
            self._sum += src
            return
        if self._count == self._length:
            self._sum += src
            self.value = self._sum / self._length
            self.initialized = True
            return
        self.value = (self.value * (self._length - 1) + src) / self._length

    def reset(self) -> None:
        self._count = 0
        self._sum = 0.0
        self.value = 0.0
        self.initialized = False


class _Vwma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._pv: deque[float] = deque(maxlen=length)
        self._vol: deque[float] = deque(maxlen=length)
        self.value = 0.0
        self.initialized = False

    def update(self, price: float, volume: float) -> None:
        self._pv.append(price * volume)
        self._vol.append(volume)
        if len(self._vol) < self._length:
            return
        denom = sum(self._vol)
        self.value = sum(self._pv) / denom if denom else 0.0
        self.initialized = True

    def reset(self) -> None:
        self._pv.clear()
        self._vol.clear()
        self.value = 0.0
        self.initialized = False


class _TypedMA:
    def __init__(self, length: int, ma_type: str) -> None:
        self._ma_type = ma_type.lower()
        if self._ma_type == "ema":
            self._ind: object = ExponentialMovingAverage(length)
        elif self._ma_type == "hma":
            self._ind = HullMovingAverage(length)
        elif self._ma_type == "wma":
            self._ind = WeightedMovingAverage(length)
        elif self._ma_type == "rma":
            self._ind = _Rma(length)
        elif self._ma_type == "vwma":
            self._ind = _Vwma(length)
        else:
            self._ind = SimpleMovingAverage(length)

    def update(self, src: float, volume: float = 0.0) -> None:
        if self._ma_type == "vwma":
            self._ind.update(src, volume)  # type: ignore[union-attr]
        else:
            self._ind.update_raw(src)  # type: ignore[union-attr]

    @property
    def initialized(self) -> bool:
        return bool(self._ind.initialized)

    @property
    def value(self) -> float:
        return float(self._ind.value)

    def reset(self) -> None:
        reset = getattr(self._ind, "reset", None)
        if callable(reset):
            reset()


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    return sqrt(sum((x - mean) ** 2 for x in window) / length)


def _ma_alignment(close: float, mas: list[float]) -> float:
    m5, m10, m20, m30, m50, m100, m200 = mas
    upward_score = 0
    upward_score += 1 if close > m5 else 0
    upward_score += 1 if m5 > m10 else 0
    upward_score += 1 if m10 > m20 else 0
    upward_score += 1 if m20 > m30 else 0
    upward_score += 1 if m30 > m50 else 0
    upward_score += 1 if m50 > m100 else 0
    upward_score += 1 if m100 > m200 else 0
    upwards = close > m5 > m10 > m20 > m30 > m50 > m100 > m200
    downwards = close < m5 < m10 < m20 < m30 < m50 < m100 < m200
    if upwards:
        return 1.0
    if downwards:
        return -1.0
    if upward_score > 5:
        return 0.5
    if upward_score < 2:
        return -0.5
    if upward_score > 3:
        return 0.25
    return -0.25


class BbMaStackAlignDipLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "sma"
    exit_type: str = "Signal"
    lookback_period: PositiveInt = 30
    bb_stdev: PositiveFloat = 2.0
    bb_length: PositiveInt = 60
    atr_length: PositiveInt = 22
    atr_mult: PositiveFloat = 6.0
    warmup_days: PositiveInt = 30


class BbMaStackAlignDipLong(Strategy):
    """Bollinger dip long gated by stacked MA alignment.

    FMZ index 4479 (Dual-Moving-Average-Matching-Strategy-Based-on-Bollinger-Bands.md).
    Long when ``highest(maAlignment, 30) == 1`` and close crosses above the lower or
    middle Bollinger band. Default exit is ``crossunder(close, upper)`` (Pine
    ``exitType=Signal``); optional ATR trailing stop when ``exit_type`` is
    TrailingStop or Both. Long-only — Pine has no short ``strategy.entry``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbMaStackAlignDipLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.exit_type not in ("Signal", "TrailingStop", "Both"):
            raise ValueError("exit_type must be Signal, TrailingStop, or Both")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        ma_type = str(config.ma_type)
        self._mas = {length: _TypedMA(length, ma_type) for length in _MA_LENGTHS}
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._align_hist: deque[float] = deque(maxlen=int(config.lookback_period))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_middle: float | None = None
        self._prev_upper: float | None = None
        self._prev_trail: float | None = None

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
            self._advance(data, trade=False, is_long=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        signals = self._advance(bar, trade=True, is_long=is_long)
        if signals is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        exit_by_signal = self.config.exit_type in ("Signal", "Both")
        exit_by_trail = self.config.exit_type in ("TrailingStop", "Both")

        if signals["buy"] and not is_long:
            if not self._has_pending():
                self._enter(OrderSide.BUY, close)
                is_long = True

        if is_long and exit_by_signal and signals["buy_exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        if is_long and exit_by_trail and signals["trail"] is not None and low <= signals["trail"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool, is_long: bool) -> dict[str, object] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        for ma in self._mas.values():
            ma.update(close, volume)
        atr_val = self._atr.update(high, low, close)
        stdev = _pine_stdev(self._closes, int(self.config.bb_length))
        if (
            stdev is None
            or atr_val is None
            or not all(ma.initialized for ma in self._mas.values())
        ):
            self._prev_close = close
            return None

        mas = [self._mas[length].value for length in _MA_LENGTHS]
        alignment = _ma_alignment(close, mas)
        self._align_hist.append(alignment)
        if len(self._align_hist) < int(self.config.lookback_period):
            self._prev_close = close
            middle = sum(list(self._closes)[-int(self.config.bb_length) :]) / int(self.config.bb_length)
            dev = float(self.config.bb_stdev) * stdev
            self._prev_middle = middle
            self._prev_upper = middle + dev
            self._prev_lower = middle - dev
            raw_trail = close - float(self.config.atr_mult) * atr_val
            self._prev_trail = raw_trail
            return None

        ma_aligned = max(self._align_hist)
        length = int(self.config.bb_length)
        middle = sum(list(self._closes)[-length:]) / length
        dev = float(self.config.bb_stdev) * stdev
        upper = middle + dev
        lower = middle - dev

        raw_trail = close - float(self.config.atr_mult) * atr_val
        if is_long and self._prev_trail is not None:
            trail = max(raw_trail, self._prev_trail)
        else:
            trail = raw_trail

        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_middle = self._prev_middle
        prev_upper = self._prev_upper
        buy = buy_exit = False
        if (
            trade
            and prev_close is not None
            and prev_lower is not None
            and prev_middle is not None
            and prev_upper is not None
        ):
            buy = ma_aligned == 1.0 and (
                _crossed_over(prev_close, prev_lower, close, lower)
                or _crossed_over(prev_close, prev_middle, close, middle)
            )
            buy_exit = _crossed_under(prev_close, prev_upper, close, upper)

        self._prev_close = close
        self._prev_lower = lower
        self._prev_middle = middle
        self._prev_upper = upper
        self._prev_trail = trail
        if not trade:
            return None
        return {"buy": buy, "buy_exit": buy_exit, "trail": trail}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-ma-stack-align-dip-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-ma-stack-align-dip-long', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ma in self._mas.values():
            ma.reset()
        self._closes.clear()
        self._align_hist.clear()
        self._atr.reset()
        self._prev_close = None
        self._prev_lower = None
        self._prev_middle = None
        self._prev_upper = None
        self._prev_trail = None
