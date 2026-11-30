from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


def sma(values: deque[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def stdev(values: deque[float]) -> float:
    if len(values) < 2:
        return 0.0
    window = list(values)
    mean = sum(window) / len(window)
    var = sum((v - mean) ** 2 for v in window) / len(window)
    return var**0.5


def crossed(prev_fast: float, prev_slow: float, fast: float, slow: float) -> bool:
    return (prev_fast <= prev_slow and fast > slow) or (prev_fast >= prev_slow and fast < slow)


class WaveTrendCipherDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    monthly_bar_spec: str = "1-MONTH-LAST-EXTERNAL"
    fast_length: PositiveInt = 4
    slow_length: PositiveInt = 33
    wt_signal_length: PositiveInt = 5
    way_overbought_level: float = 33.0
    overbought_level: float = 25.0
    way_oversold_level: float = -33.0
    oversold_level: float = -25.0
    accumulating_level: float = 0.0
    ao_bull_threshold: float = -10.0
    ao_bear_threshold: float = 5.0
    vol_length: PositiveInt = 20
    vol_stddev_threshold: PositiveFloat = 2.0
    ao_weekly_threshold: float = 0.0
    bull_start_fraction: PositiveFloat = 0.30
    golden_buy_fraction: PositiveFloat = 0.00006
    way_oversold_fraction: PositiveFloat = 0.00004
    oversold_fraction: PositiveFloat = 0.00002
    crossover_fraction: PositiveFloat = 0.00002
    overbought_close_fraction: PositiveFloat = 0.00005
    way_overbought_close_fraction: PositiveFloat = 0.00006
    max_legs_per_cycle: PositiveInt = 30
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 180


class WaveTrendCipherDcaLong(Strategy):
    """Cipher WaveTrend DCA long with monthly AO regime and weekly golden zones.

    FMZ index 3492 (Intelligent-Wave-Trend-Dollar-Cost-Averaging-Cyclical-Trading-
    Strategy.md). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL`` with native
    ``1-WEEK`` / ``1-MONTH`` bars for ``request.security`` AO paths. Long-only DCA
    pyramids scale from cycle-start frozen equity; partial exits mirror Pine leg
    loops. ``bull_start_fraction`` capped at ``notional_fraction`` (0.3).

    Review 2026-08-14: fixed malformed ``default.json`` (monthly_bar_spec quote).
    """

    def __init__(self, config: WaveTrendCipherDcaLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.weekly_bar_type = BarType.from_str(f"{config.instrument_id}-{config.weekly_bar_spec}")
        self.monthly_bar_type = BarType.from_str(f"{config.instrument_id}-{config.monthly_bar_spec}")
        self._vol_sma = SimpleMovingAverage(int(config.vol_length))
        self._vol_window: deque[float] = deque(maxlen=int(config.vol_length))
        self._esa: float | None = None
        self._dev_ema: float | None = None
        self._fast_wt: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=int(config.wt_signal_length))
        self._prev_fast_wt: float | None = None
        self._prev_slow_wt: float | None = None
        self._weekly_hl2: deque[float] = deque(maxlen=int(config.slow_length))
        self._weekly_fast_sma: deque[float] = deque(maxlen=int(config.fast_length))
        self._weekly_slow_sma: deque[float] = deque(maxlen=int(config.slow_length))
        self._weekly_ao = 0.0
        self._monthly_hl2: deque[float] = deque(maxlen=int(config.slow_length))
        self._monthly_fast_sma: deque[float] = deque(maxlen=int(config.fast_length))
        self._monthly_slow_sma: deque[float] = deque(maxlen=int(config.slow_length))
        self._monthly_ao_history: deque[float] = deque(maxlen=3)
        self._prev_is_bull = False
        self._cycle_equity: float | None = None
        self._leg_count = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.request_bars(self.monthly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.weekly_bar_type)
        self.subscribe_bars(self.monthly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.weekly_bar_type:
            self._update_weekly_ao(data)
        elif data.bar_type == self.monthly_bar_type:
            self._update_monthly_ao(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._update_weekly_ao(bar)
            return
        if bar.bar_type == self.monthly_bar_type:
            self._update_monthly_ao(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        state = self._advance(bar, trade=True)
        if state is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._manage_exits(state)

        if self._has_pending():
            return

        self._maybe_buy(state, bar.close.as_double())

    def _update_weekly_ao(self, bar: Bar) -> None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._weekly_hl2.append(hl2)
        self._weekly_fast_sma.append(hl2)
        self._weekly_slow_sma.append(hl2)
        fast = sma(self._weekly_fast_sma)
        slow = sma(self._weekly_slow_sma)
        if fast is not None and slow is not None:
            self._weekly_ao = fast - slow

    def _update_monthly_ao(self, bar: Bar) -> None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._monthly_hl2.append(hl2)
        self._monthly_fast_sma.append(hl2)
        self._monthly_slow_sma.append(hl2)
        fast = sma(self._monthly_fast_sma)
        slow = sma(self._monthly_slow_sma)
        if fast is not None and slow is not None:
            self._monthly_ao_history.append(fast - slow)

    def _monthly_regime(self) -> tuple[bool, bool, bool]:
        if len(self._monthly_ao_history) < 3:
            return False, False, False
        ao0, ao1, ao2 = (
            self._monthly_ao_history[-1],
            self._monthly_ao_history[-2],
            self._monthly_ao_history[-3],
        )
        is_bull = ao0 > ao1 > ao2 and ao0 > float(self.config.ao_bull_threshold)
        is_bear = ao0 > float(self.config.ao_bear_threshold) and ao1 > ao0
        bull_start = is_bull and not self._prev_is_bull
        self._prev_is_bull = is_bull
        return is_bull, is_bear, bull_start

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        ap = (high + low + close) / 3.0

        self._vol_window.append(volume)
        self._vol_sma.update_raw(volume)

        fast_len = int(self.config.fast_length)
        slow_len = int(self.config.slow_length)
        self._esa = ema_next(self._esa, ap, fast_len)
        self._dev_ema = ema_next(self._dev_ema, abs(ap - self._esa), fast_len)
        if self._esa is None or self._dev_ema is None:
            return None
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._dev_ema)
        self._fast_wt = ema_next(self._fast_wt, ci, slow_len)
        if self._fast_wt is None:
            return None
        self._wt1_history.append(self._fast_wt)
        if len(self._wt1_history) < int(self.config.wt_signal_length):
            return None
        slow_wt = sum(self._wt1_history) / len(self._wt1_history)

        if self._prev_fast_wt is None or self._prev_slow_wt is None:
            self._prev_fast_wt = self._fast_wt
            self._prev_slow_wt = slow_wt
            return None

        fast_wt = self._fast_wt
        wave_diff = fast_wt - slow_wt
        if slow_wt > 0.0 and fast_wt > 0.0:
            wave_trend = max(slow_wt, fast_wt)
        elif slow_wt < 0.0 and fast_wt < 0.0:
            wave_trend = min(slow_wt, fast_wt)
        else:
            wave_trend = 0.0

        is_cross = crossed(self._prev_fast_wt, self._prev_slow_wt, fast_wt, slow_wt)
        is_cross_up = wave_diff > 0.0
        is_cross_down = wave_diff < 0.0

        _, is_bear, bull_start = self._monthly_regime()
        is_start_accumulating = wave_trend <= float(self.config.accumulating_level) and not is_bear
        is_start_selling = wave_trend > float(self.config.accumulating_level)
        is_way_oversold = wave_trend < float(self.config.way_oversold_level)
        is_oversold = wave_trend < float(self.config.oversold_level)
        is_overbought = wave_trend > float(self.config.overbought_level)
        is_way_overbought = wave_trend > float(self.config.way_overbought_level)

        vol_mean = float(self._vol_sma.value) if self._vol_sma.initialized else 0.0
        vol_spike = volume > (vol_mean + float(self.config.vol_stddev_threshold) * stdev(self._vol_window))
        is_golden = (
            vol_spike
            and self._weekly_ao < float(self.config.ao_weekly_threshold)
            and not is_bear
        )
        is_bull, _, _ = self._monthly_regime()
        is_market_top = vol_spike and self._weekly_ao > -float(self.config.ao_weekly_threshold) and is_bull

        self._prev_fast_wt = fast_wt
        self._prev_slow_wt = slow_wt

        if not trade:
            return None

        return {
            "is_cross": is_cross,
            "is_cross_up": is_cross_up,
            "is_cross_down": is_cross_down,
            "is_start_accumulating": is_start_accumulating,
            "is_start_selling": is_start_selling,
            "is_way_oversold": is_way_oversold,
            "is_oversold": is_oversold,
            "is_overbought": is_overbought,
            "is_way_overbought": is_way_overbought,
            "is_golden": is_golden,
            "bull_start": bull_start,
            "is_bear": is_bear,
            "is_market_top": is_market_top,
        }

    def _maybe_buy(self, state: dict[str, float | bool], price: float) -> None:
        buy_signal = (
            (state["is_cross"] and state["is_cross_up"] and state["is_start_accumulating"])
            or state["is_golden"]
            or state["bull_start"]
        )
        if not buy_signal or self._leg_count >= int(self.config.max_legs_per_cycle):
            return

        if self._cycle_equity is None:
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            balance = account.balance_total(self.instrument.settlement_currency) if account else None
            self._cycle_equity = balance.as_double() if balance else None

        if state["is_golden"]:
            fraction = float(self.config.golden_buy_fraction)
        elif state["bull_start"]:
            fraction = min(float(self.config.bull_start_fraction), float(self.config.notional_fraction))
        elif state["is_way_oversold"]:
            fraction = float(self.config.way_oversold_fraction)
        elif state["is_oversold"]:
            fraction = float(self.config.oversold_fraction)
        elif state["is_cross"]:
            fraction = float(self.config.crossover_fraction)
        else:
            return

        self._enter_long(price, fraction)

    def _manage_exits(self, state: dict[str, float | bool]) -> None:
        sell_signal = (
            (state["is_cross"] and state["is_cross_down"] and state["is_start_selling"])
            or state["is_bear"]
            or state["is_market_top"]
        )
        if not sell_signal:
            return

        if state["is_bear"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_cycle()
            return

        if state["is_way_overbought"] or state["is_market_top"]:
            self._close_legs(float(self.config.way_overbought_close_fraction))
        elif state["is_overbought"]:
            self._close_legs(float(self.config.overbought_close_fraction))
        elif state["is_start_selling"]:
            self._close_fraction(0.5)

    def _close_legs(self, pct: float) -> None:
        if self._leg_count <= 0:
            return
        trades_to_close = int(self._leg_count * pct)
        loops = max(1, trades_to_close + 1) if trades_to_close == 0 else trades_to_close + 1
        per_leg = 1.0 / max(self._leg_count, 1)
        self._close_fraction(min(1.0, per_leg * loops))

    def _close_fraction(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            self._reset_cycle()
            return
        pos = positions[0]
        raw = float(pos.quantity.as_double()) * min(max(fraction, 0.0), 1.0)
        if raw <= 0.0:
            return
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )
        if float(pos.quantity.as_double()) * (1.0 - fraction) <= 0.0:
            self._reset_cycle()
        else:
            self._leg_count = max(0, self._leg_count - 1)

    def _enter_long(self, price: float, fraction: float) -> None:
        assert self.instrument is not None
        equity = self._cycle_equity
        if equity is None:
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            balance = account.balance_total(self.instrument.settlement_currency) if account else None
            equity = balance.as_double() if balance else 0.0
            self._cycle_equity = equity
        raw = equity * fraction / (price * float(self.instrument.multiplier))
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._leg_count += 1

    def _reset_cycle(self) -> None:
        self._cycle_equity = None
        self._leg_count = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)
        self.unsubscribe_bars(self.monthly_bar_type)

    def on_reset(self) -> None:
        self._vol_sma.reset()
        self._vol_window.clear()
        self._esa = None
        self._dev_ema = None
        self._fast_wt = None
        self._wt1_history.clear()
        self._prev_fast_wt = None
        self._prev_slow_wt = None
        self._weekly_hl2.clear()
        self._weekly_fast_sma.clear()
        self._weekly_slow_sma.clear()
        self._weekly_ao = 0.0
        self._monthly_hl2.clear()
        self._monthly_fast_sma.clear()
        self._monthly_slow_sma.clear()
        self._monthly_ao_history.clear()
        self._prev_is_bull = False
        self._reset_cycle()
