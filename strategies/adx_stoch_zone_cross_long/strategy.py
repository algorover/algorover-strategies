from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value


class _PineAdx:
    def __init__(self, period: int) -> None:
        self._atr = _WilderRma(period)
        self._plus = _WilderRma(period)
        self._minus = _WilderRma(period)
        self._adx = _WilderRma(period)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        atr = self._atr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if atr is None or plus_r is None or minus_r is None:
            return
        plus_di = 0.0 if atr == 0.0 else 100.0 * plus_r / atr
        minus_di = 0.0 if atr == 0.0 else 100.0 * minus_r / atr
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class AdxStochZoneCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    stoch_k_period: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 3
    stoch_d_period: PositiveInt = 3
    stoch_overbought: PositiveFloat = 80.0
    stoch_oversold: PositiveFloat = 20.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AdxStochZoneCrossLong(Strategy):
    """ADX trend filter with stochastic zone cross long-only entries.

    FMZ index 5389 (Trend-Confirmation-Stochastic-Oscillation-Strategy). Long when
    ADX exceeds threshold and smoothed %K crosses above %D in the oversold zone;
    ``strategy.close`` when ADX holds and %K crosses below %D in overbought. Manual
    Pine ADX and ``ta.sma(ta.stoch(...))`` smoothing. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AdxStochZoneCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._adx = _PineAdx(int(config.adx_period))
        k_len = int(config.stoch_k_period)
        self._stoch_highs: deque[float] = deque(maxlen=k_len)
        self._stoch_lows: deque[float] = deque(maxlen=k_len)
        self._raw_k_hist: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._smooth_k_hist: deque[float] = deque(maxlen=int(config.stoch_d_period))
        self._prev_k: float | None = None
        self._prev_d: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        if sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)

    def _stoch_pair(self, close: float) -> tuple[float, float] | None:
        if len(self._stoch_highs) < int(self.config.stoch_k_period):
            return None
        lo, hi = min(self._stoch_lows), max(self._stoch_highs)
        raw_k = 50.0 if hi <= lo else 100.0 * (close - lo) / (hi - lo)
        self._raw_k_hist.append(raw_k)
        if len(self._raw_k_hist) < int(self.config.stoch_smooth_k):
            return None
        smooth_k = sum(self._raw_k_hist) / len(self._raw_k_hist)
        self._smooth_k_hist.append(smooth_k)
        if len(self._smooth_k_hist) < int(self.config.stoch_d_period):
            return None
        d_val = sum(self._smooth_k_hist) / len(self._smooth_k_hist)
        return smooth_k, d_val

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_k = self._prev_k
        prev_d = self._prev_d
        self._stoch_highs.append(high)
        self._stoch_lows.append(low)
        self._adx.update(high, low, close)
        pair = self._stoch_pair(close)
        if not self._adx.initialized or pair is None:
            return None
        k_val, d_val = pair
        self._prev_k = k_val
        self._prev_d = d_val
        if not trade or prev_k is None or prev_d is None:
            return None
        adx_ok = self._adx.adx > float(self.config.adx_threshold)
        buy = (
            adx_ok
            and _crossed_over(prev_k, prev_d, k_val, d_val)
            and k_val < float(self.config.stoch_oversold)
        )
        sell = (
            adx_ok
            and _crossed_under(prev_k, prev_d, k_val, d_val)
            and k_val > float(self.config.stoch_overbought)
        )
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx_stoch_zone_cross_long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="adx_stoch_zone_cross_long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
