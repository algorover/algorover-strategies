from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage, WeightedMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _hma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    data = list(values)
    half = max(1, round(length * 0.5))
    root = max(1, round(length ** 0.5))

    def wma(series: list[float], period: int) -> float:
        weights = sum(range(1, period + 1))
        return sum(series[-period + i] * (i + 1) for i in range(period)) / weights

    wma_half = wma(data, half)
    wma_full = wma(data, length)
    diff_series = deque([2.0 * wma_half - wma_full], maxlen=root + 1)
    for _ in range(root - 1):
        diff_series.append(2.0 * wma_half - wma_full)
    return wma(list(diff_series), min(root, len(diff_series)))


def _tema(values: deque[float], length: int) -> float | None:
    if len(values) < length * 3:
        return None
    data = list(values)

    def ema(series: list[float], period: int) -> float:
        k = 2.0 / (period + 1)
        val = series[0]
        for x in series[1:]:
            val = x * k + val * (1.0 - k)
        return val

    ema1 = ema(data[-length * 3 :], length)
    ema2 = ema([ema1] * length, length)
    ema3 = ema([ema2] * length, length)
    return 3.0 * (ema1 - ema2) + ema3


def _dema(values: deque[float], length: int) -> float | None:
    if len(values) < length * 2:
        return None
    data = list(values)

    def ema(series: list[float], period: int) -> float:
        k = 2.0 / (period + 1)
        val = series[0]
        for x in series[1:]:
            val = x * k + val * (1.0 - k)
        return val

    ema1 = ema(data[-length * 2 :], length)
    ema2 = ema([ema1] * length, length)
    return 2.0 * ema1 - ema2


class AdaptiveMaMatrixAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    fast_ma_length: PositiveInt = 9
    slow_ma_length: PositiveInt = 19
    fast_ma_type: str = "SMA"
    slow_ma_type: str = "SMA"
    atr_period: PositiveInt = 14
    atr_filter_mult: PositiveFloat = 1.5
    use_trend_filter: bool = True
    min_volume: float = 10.0
    volatility_threshold: PositiveFloat = 0.01
    trading_start_hour: int = 9
    trading_end_hour: int = 16
    trail_offset_mult: PositiveFloat = 0.5
    profit_target_atr_mult: PositiveFloat = 1.2
    fixed_stop_mult: PositiveFloat = 1.3
    volume_avg_period: PositiveInt = 10
    volume_spike_ratio: PositiveFloat = 1.2
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 90


class AdaptiveMaMatrixAtrBracketFlip(Strategy):
    """Dual selectable MAs with 15m trend filter and ATR brackets.

    FMZ index 4155 (Multi-Dimensional-Adaptive-Moving-Average-Matrix-with-ATR-Powered-Precision-Trading-Strategy.md).
    Pine default SMA9/SMA19 alignment plus ATR distance, volume spike, volatility cap and
    ``request.security(..., \"15\", ...)`` SMA trend filter; ``strategy.exit`` ATR stop/target/trail.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; HTF ``15`` → ``15-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: AdaptiveMaMatrixAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        cap = max(int(config.fast_ma_length), int(config.slow_ma_length)) + 5
        self._closes: deque[float] = deque(maxlen=cap * 4)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_avg_period) + 2)
        self._htf_fast = SimpleMovingAverage(int(config.fast_ma_length))
        self._htf_slow = SimpleMovingAverage(int(config.slow_ma_length))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._volume_avg = SimpleMovingAverage(int(config.volume_avg_period))
        self._htf_trend = 0
        self._htf_ready = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
        self._extreme = 0.0
        self._entry_price = 0.0
        self._hold_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        flattened_by_hold = False

        if is_long or is_short:
            self._hold_bars += 1
            if self._hold_bars >= int(self.config.max_hold_bars):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
                flattened_by_hold = True
            elif self._manage_exit(high, low, close, is_long=is_long):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
                is_long = is_short = False

        signals = self._advance(bar, trade=True)
        if flattened_by_hold or signals is None or self._has_pending() or is_long or is_short:
            return

        if signals["long"]:
            self._enter(OrderSide.BUY, close)
            self._arm_bracket(close, high, low, long=True, atr=signals["atr"])
        elif signals["short"]:
            self._enter(OrderSide.SELL, close)
            self._arm_bracket(close, high, low, long=False, atr=signals["atr"])

    def _advance_htf(self, close: float) -> None:
        self._htf_fast.update_raw(close)
        self._htf_slow.update_raw(close)
        if self._htf_fast.initialized and self._htf_slow.initialized:
            fast = float(self._htf_fast.value)
            slow = float(self._htf_slow.value)
            if fast > slow:
                self._htf_trend = 1
            elif fast < slow:
                self._htf_trend = -1
            else:
                self._htf_trend = 0
            self._htf_ready = True

    def _ma(self, kind: str, length: int) -> float | None:
        closes = self._closes
        if len(closes) < length:
            return None
        if kind == "EMA":
            ema = ExponentialMovingAverage(length)
            for value in closes:
                ema.update_raw(value)
            return float(ema.value) if ema.initialized else None
        if kind == "WMA":
            wma = WeightedMovingAverage(length)
            for value in closes:
                wma.update_raw(value)
            return float(wma.value) if wma.initialized else None
        if kind == "HMA":
            return _hma(closes, length)
        if kind == "TEMA":
            return _tema(closes, length)
        if kind == "DEMA":
            return _dema(closes, length)
        if kind == "SMMA":
            rma = None
            for value in list(closes)[-length:]:
                rma = value if rma is None else (rma * (length - 1) + value) / length
            return rma
        sma = SimpleMovingAverage(length)
        for value in closes:
            sma.update_raw(value)
        return float(sma.value) if sma.initialized else None

    def _hour_allowed(self, ts_event: int) -> bool:
        hour = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).hour
        start = int(self.config.trading_start_hour)
        end = int(self.config.trading_end_hour)
        return start <= hour <= end

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        self._atr.update_raw(high, low, close)
        self._volume_avg.update_raw(volume)
        fast_len = int(self.config.fast_ma_length)
        slow_len = int(self.config.slow_ma_length)
        if not self._atr.initialized or not self._volume_avg.initialized:
            return None
        fast_ma = self._ma(self.config.fast_ma_type, fast_len)
        slow_ma = self._ma(self.config.slow_ma_type, slow_len)
        if fast_ma is None or slow_ma is None:
            return None
        if self.config.use_trend_filter and not self._htf_ready:
            return None

        atr = float(self._atr.value)
        volatility = atr / close if close else 0.0
        volume_ok = volume >= float(self.config.min_volume)
        volume_spike = volume > float(self.config.volume_spike_ratio) * float(self._volume_avg.value)
        time_ok = self._hour_allowed(bar.ts_event)
        volatility_ok = volatility <= float(self.config.volatility_threshold)
        trend_long_ok = (not self.config.use_trend_filter) or self._htf_trend >= 0
        trend_short_ok = (not self.config.use_trend_filter) or self._htf_trend <= 0
        atr_mult = float(self.config.atr_filter_mult)
        atr_filter_long = close > slow_ma + atr * atr_mult
        atr_filter_short = close < slow_ma - atr * atr_mult
        ma_above = close > fast_ma and fast_ma > slow_ma
        ma_below = close < fast_ma and fast_ma < slow_ma
        filters = volume_ok and volume_spike and time_ok and volatility_ok
        long_cond = ma_above and trend_long_ok and atr_filter_long and filters
        short_cond = ma_below and trend_short_ok and atr_filter_short and filters
        if not trade:
            return None
        return {"long": long_cond, "short": short_cond, "atr": atr}

    def _arm_bracket(self, close: float, high: float, low: float, *, long: bool, atr: float) -> None:
        self._entry_price = close
        self._hold_bars = 0
        stop_mult = float(self.config.fixed_stop_mult)
        tp_mult = float(self.config.profit_target_atr_mult)
        trail = float(self.config.trail_offset_mult) * atr
        if long:
            self._stop_price = close - atr * stop_mult
            self._take_profit_price = close + atr * tp_mult
            self._extreme = high
            self._trail_stop = self._extreme - trail
        else:
            self._stop_price = close + atr * stop_mult
            self._take_profit_price = close - atr * tp_mult
            self._extreme = low
            self._trail_stop = self._extreme + trail

    def _manage_exit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0:
            return False
        trail = float(self.config.trail_offset_mult) * float(self._atr.value)
        if is_long:
            self._extreme = max(self._extreme, high)
            self._trail_stop = max(self._trail_stop, self._extreme - trail)
            if low <= self._stop_price or low <= self._trail_stop:
                return True
            return high >= self._take_profit_price
        self._extreme = min(self._extreme, low)
        self._trail_stop = min(self._trail_stop, self._extreme + trail)
        if high >= self._stop_price or high >= self._trail_stop:
            return True
        return low <= self._take_profit_price

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
        self._extreme = 0.0
        self._entry_price = 0.0
        self._hold_bars = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-ma-matrix-atr-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-ma-matrix-atr-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        self._htf_fast.reset()
        self._htf_slow.reset()
        self._atr.reset()
        self._volume_avg.reset()
        self._htf_trend = 0
        self._htf_ready = False
        self._clear_bracket()
