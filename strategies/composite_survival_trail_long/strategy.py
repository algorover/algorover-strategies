from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


class _WilderRma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._count = 0
        self._sum = 0.0
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, x: float) -> float | None:
        if self.value is None:
            self._count += 1
            self._sum += x
            if self._count < self.period:
                return None
            self.value = self._sum / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + x) / self.period
        return self.value

    def reset(self) -> None:
        self._count = 0
        self._sum = 0.0
        self.value = None


class _CompositeScore:
    """Pine ``kyukarna`` composite from FMZ 4080."""

    def __init__(self) -> None:
        self._di_period = 14
        self._adx_smooth = 14
        self._percent_r_period = 14
        self._ad_period = 14
        self._atr_period = 5
        self._ema_fast = 12
        self._ema_slow = 29
        self._macd_signal = 9
        self._rsi_smooth = 3
        self._ema_cross_fast = 5
        self._ema_cross_slow = 26
        self._rsi_high = 58.0
        self._rsi_low = 42.0
        self._atr_mult = 2.0
        self._plus_dm = _WilderRma(self._di_period)
        self._minus_dm = _WilderRma(self._di_period)
        self._tr_rma = _WilderRma(self._di_period)
        self._adx_rma = _WilderRma(self._adx_smooth)
        self._trial_ema = ExponentialMovingAverage(5)
        self._macd_fast = ExponentialMovingAverage(self._ema_fast)
        self._macd_slow = ExponentialMovingAverage(self._ema_slow)
        self._macd_signal_ema = ExponentialMovingAverage(self._macd_signal)
        self._rsi_gain = _WilderRma(self._di_period)
        self._rsi_loss = _WilderRma(self._di_period)
        self._rsi_ema = ExponentialMovingAverage(self._rsi_smooth)
        self._ema_a = ExponentialMovingAverage(self._ema_cross_fast)
        self._ema_b = ExponentialMovingAverage(self._ema_cross_slow)
        self._percent_r_ema = ExponentialMovingAverage(self._rsi_smooth)
        self._close3_ema = ExponentialMovingAverage(3)
        self._atr = AverageTrueRange(self._atr_period, ma_type=MovingAverageType.WILDER)
        self._highs: deque[float] = deque(maxlen=self._percent_r_period)
        self._lows: deque[float] = deque(maxlen=self._percent_r_period)
        self._ad_num: deque[float] = deque(maxlen=self._ad_period)
        self._ad_den: deque[float] = deque(maxlen=self._ad_period)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_kimnjg: float | None = None
        self._prev_trial: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._trend_dir = 1
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> float | None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None

        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        prev_close = self._prev_close
        assert prev_close is not None
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))

        plus_r = self._plus_dm.update(plus_dm)
        minus_r = self._minus_dm.update(minus_dm)
        tr_r = self._tr_rma.update(tr)
        if plus_r is None or minus_r is None or tr_r is None or tr_r == 0.0:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None

        plus_di = 100.0 * plus_r / tr_r
        minus_di = 100.0 * minus_r / tr_r
        di_sum = plus_di + minus_di
        dx = 0.0 if di_sum == 0.0 else 100.0 * abs(plus_di - minus_di) / di_sum
        trial_sig = self._adx_rma.update(dx)
        if trial_sig is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None

        self._trial_ema.update_raw(trial_sig)
        if not self._trial_ema.initialized:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        trial_increasing = trial_sig > float(self._trial_ema.value)

        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        ujghd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal_ema.update_raw(ujghd)
        if not self._macd_signal_ema.initialized:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        wrtycv = float(self._macd_signal_ema.value)
        kimnjg = ujghd - wrtycv

        change = close - prev_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        gain_r = self._rsi_gain.update(gain)
        loss_r = self._rsi_loss.update(loss)
        if gain_r is None or loss_r is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        if loss_r == 0.0:
            lilo = 100.0 if gain_r > 0.0 else 0.0
        elif gain_r == 0.0:
            lilo = 0.0
        else:
            lilo = 100.0 - 100.0 / (1.0 + gain_r / loss_r)
        self._rsi_ema.update_raw(lilo)
        if not self._rsi_ema.initialized:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        juylknlilo = float(self._rsi_ema.value)

        self._ema_a.update_raw(close)
        self._ema_b.update_raw(close)
        if not self._ema_a.initialized or not self._ema_b.initialized:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None

        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._percent_r_period:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        hi = max(self._highs)
        lo = min(self._lows)
        percent_r = 0.0 if hi == lo else 100.0 * (close - hi) / (hi - lo)
        self._percent_r_ema.update_raw(percent_r)
        if not self._percent_r_ema.initialized:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        juylknpercent_r = float(self._percent_r_ema.value)

        if high == low:
            ad = 0.0
        else:
            ad = (2.0 * close - low - high) / (high - low) * volume
        self._ad_num.append(ad)
        self._ad_den.append(volume)
        if len(self._ad_num) < self._ad_period:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        kilo_value = sum(self._ad_num) / sum(self._ad_den) if sum(self._ad_den) else 0.0

        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        atr = float(self._atr.value)
        mid = (high + low) / 2.0
        raw_long = mid - self._atr_mult * atr
        raw_short = mid + self._atr_mult * atr
        long_prev = self._long_stop if self._long_stop is not None else raw_long
        short_prev = self._short_stop if self._short_stop is not None else raw_short
        long_stop = max(raw_long, long_prev) if prev_close > long_prev else raw_long
        short_stop = min(raw_short, short_prev) if prev_close < short_prev else raw_short
        prior_dir = self._trend_dir
        if prior_dir == -1 and close > short_prev:
            self._trend_dir = 1
        elif prior_dir == 1 and close < long_prev:
            self._trend_dir = -1
        self._long_stop, self._short_stop = long_stop, short_stop

        prev_kimnjg = self._prev_kimnjg
        fitur = 1 if ujghd > 0 and ujghd > wrtycv else 0 if ujghd > 0 else -1
        if kimnjg >= 0.0:
            mitur = 1 if prev_kimnjg is not None and kimnjg > prev_kimnjg else 0
        else:
            mitur = 0 if prev_kimnjg is not None and kimnjg > prev_kimnjg else -1
        ritur = 1 if juylknlilo > self._rsi_high else -1 if juylknlilo < self._rsi_low else 0
        circuits = 1 if float(self._ema_a.value) > float(self._ema_b.value) else -1
        self._close3_ema.update_raw(close)
        ema3_val = float(self._close3_ema.value) if self._close3_ema.initialized else close
        trial_points = (1 if close > ema3_val else -1) if trial_increasing else 0
        virar = 1 if juylknpercent_r > -self._rsi_low else -1 if juylknpercent_r < -self._rsi_high else 0
        chikar = 1 if kilo_value > 0.1 else -1 if kilo_value < -0.1 else 0
        sitar = self._trend_dir

        score = fitur + mitur + ritur + circuits + trial_points + virar + chikar + sitar
        self._prev_kimnjg = kimnjg
        self._prev_trial = trial_sig
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        self._ready = True
        return float(score)

    def reset(self) -> None:
        self.__init__()


class CompositeSurvivalTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 120


class CompositeSurvivalTrailLong(Strategy):
    """Composite indicator survival-level trail long.

    FMZ index 4080 (多时间框架自适应追踪止损策略Multi-timeframe-Adaptive-Tracking-Stop-Loss-Strategy.md).
    Pine ``kyukarna`` weighted sub-signals set ``LTN`` survival level on zero-cross; long when
    ``high > LTN`` in green regime, ``strategy.close`` when ``low < LTN`` in red. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-18: zero-cross reset must compare raw ``currentP[1]``, not zeroed ``currentPNew``.
    """

    def __init__(self, config: CompositeSurvivalTrailLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._score = _CompositeScore()
        self._prev_raw: float | None = None
        self._score_new = 0.0
        self._exit_requested = False
        self._ltn = 0.0
        self._bullish = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        entry_sig, exit_sig = signals["entry"], signals["exit"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        pending = self._pending_orders()
        # flat 时若旧开仓仍在途，退出信号仍须先撤销该开仓。
        if exit_sig and (is_long or any(not order.is_reduce_only for order in pending)):
            self._exit_requested = True
        if self._exit_requested:
            for order in pending:
                if order.is_reduce_only:
                    continue
                if (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                    self.cancel_order(order)
            if pending:
                return
            if is_long:
                # 平仓拒绝后保持退出目标，直到真实空仓。
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._exit_requested = False
            return
        if pending:
            return
        if entry_sig and not is_long:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        raw = self._score.update(high=high, low=low, close=close, volume=volume)
        if raw is None:
            return None

        prev_raw = self._prev_raw
        if prev_raw is not None and raw >= 0.0 and prev_raw <= 0.0:
            score_new = 0.0
        elif prev_raw is not None and raw <= 0.0 and prev_raw >= 0.0:
            score_new = 0.0
        else:
            score_new = raw

        prev_for_ltn = self._score_new
        if prev_for_ltn < 0.0 and score_new >= 0.0:
            self._ltn = high * 1.005
            self._bullish = True
        elif prev_for_ltn > 0.0 and score_new <= 0.0:
            self._ltn = low * 0.995
            self._bullish = False

        self._score_new = score_new
        self._prev_raw = raw

        if not trade:
            return None
        entry = high > self._ltn and self._bullish and self._ltn > 0.0
        exit_ = low < self._ltn and not self._bullish and self._ltn > 0.0
        return {"entry": entry, "exit": exit_}

    def _pending_orders(self) -> list:
        """合并开放与在途委托，退出期间只撤过期增仓单。"""
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """按当前权益、持仓和未完成开仓单预留计算受管开仓量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except RuntimeError:
            # 快照不可用时禁止增仓；reduce-only 平仓仍独立执行。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="composite-survival-trail-long", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="composite-survival-trail-long", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._score.reset()
        self._prev_raw = None
        self._score_new = 0.0
        self._exit_requested = False
        self._ltn = 0.0
        self._bullish = False
