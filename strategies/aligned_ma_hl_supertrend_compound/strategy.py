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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights)) / sum(weights)


def _hma(values: deque[float], period: int, diff_hist: deque[float]) -> float | None:
    if period < 2:
        return _wma(values, period)
    half = max(1, period // 2)
    wma_half = _wma(values, half)
    wma_full = _wma(values, period)
    if wma_half is None or wma_full is None:
        return None
    diff_hist.append(2.0 * wma_half - wma_full)
    sqrt_len = max(1, int(period**0.5))
    return _wma(diff_hist, sqrt_len)


class _PineSuperTrend:
    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    @property
    def pine_dir(self) -> int:
        return -self.trend

    def line(self) -> float | None:
        if self.up is None or self.down is None:
            return None
        return self.up if self.trend == 1 else self.down

    def update(self, high: float, low: float, close: float, atr: float) -> None:
        raw_up = (high + low) / 2.0 - self.multiplier * atr
        raw_down = (high + low) / 2.0 + self.multiplier * atr
        if self.up is None or self.down is None:
            prior_up, prior_down, prior_trend = raw_up, raw_down, self.trend
            self.up, self.down = raw_up, raw_down
        else:
            prior_up, prior_down, prior_trend = self.up, self.down, self.trend
            prev_close = close if self.prev_close is None else self.prev_close
            self.up = max(raw_up, prior_up) if prev_close > prior_up else raw_up
            self.down = min(raw_down, prior_down) if prev_close < prior_down else raw_down
        if prior_trend == -1 and close > prior_down:
            self.trend = 1
        elif prior_trend == 1 and close < prior_up:
            self.trend = -1
        self.prev_close = close

    def reset(self) -> None:
        self.up = self.down = self.prev_close = None
        self.trend = 1


class AlignedMaHlSupertrendCompoundConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    include_partially_aligned: bool = True
    high_low_period: PositiveInt = 22
    lookback_period: PositiveInt = 10
    dir_t_bars: PositiveInt = 1
    dir_r_bars: PositiveInt = 30
    pma_length: PositiveInt = 10
    pma_shift: PositiveInt = 2
    supertrend_mult: PositiveFloat = 3.0
    supertrend_length: PositiveInt = 22
    risk_reward: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 120


class AlignedMaHlSupertrendCompound(Strategy):
    """HMA stack + cumulative high/low bundle with SuperTrend trailing exits.

    FMZ index 3736 (复合趋势跟踪策略Compound-Trend-Following-Strategy.md). Executable Pine v4:
    long when aligned MA and cumulative HL directions are bullish, PMA slope up, SuperTrend bearish
    (``dir != -1``), and ``low > trailingStop``; short is mirrored. Exits via ratcheting SuperTrend
    stop and ``strategy.close`` on opposite SuperTrend direction. ``considerYearlyHighLow`` default
    false leaves yearly filters always true. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    ``notional_fraction`` replaces Pine sizing. Review 2026-08-17: short stop exit uses ``high`` (not
    ``low``) vs trailing stop, matching Pine ``strategy.exit`` stop semantics.
    """

    def __init__(self, config: AlignedMaHlSupertrendCompoundConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=250)
        self._highs: deque[float] = deque(maxlen=int(config.high_low_period) + 1)
        self._lows: deque[float] = deque(maxlen=int(config.high_low_period) + 1)
        self._hma_hist: dict[int, deque[float]] = {
            length: deque(maxlen=250) for length in (5, 10, 20, 30, 50, 100, 200)
        }
        self._hma_diff: dict[int, deque[float]] = {
            length: deque(maxlen=max(length, int(length**0.5) + 1))
            for length in (5, 10, 20, 30, 50, 100, 200)
        }
        self._alignment_hist: deque[float] = deque(maxlen=int(config.lookback_period))
        self._alignment_index_hist: deque[float] = deque(maxlen=max(int(config.dir_r_bars), 2) + 1)
        self._hl_hist: deque[int] = deque(maxlen=int(config.lookback_period))
        self._hl_index_hist: deque[float] = deque(maxlen=max(int(config.dir_r_bars), 2) + 1)
        self._pma = ExponentialMovingAverage(int(config.pma_length))
        self._pma_hist: deque[float] = deque(maxlen=int(config.pma_shift) + 1)
        self._atr = AverageTrueRange(int(config.supertrend_length), ma_type=MovingAverageType.WILDER)
        self._supertrend = _PineSuperTrend(float(config.supertrend_mult))
        self._trailing_stop: float | None = None
        self._alignment_dir = 0
        self._hl_dir = 0
        self._prev_alignment_dir = 0
        self._prev_hl_dir = 0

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
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and state["trailing_stop"] is not None and low <= state["trailing_stop"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            self._trailing_stop = None
        if is_short and state["trailing_stop"] is not None and high >= state["trailing_stop"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            self._trailing_stop = None

        if is_long and state["close_buy"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            self._trailing_stop = None
        if is_short and state["close_sell"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            self._trailing_stop = None

        if state["buy_entry"] and (state["risk_free"] or not is_long):
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
                self._trailing_stop = state["trailing_stop"]
        elif state["sell_entry"] and (state["risk_free"] or not is_short):
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._trailing_stop = None
            if not is_short:
                self._enter(OrderSide.SELL, close)
                self._trailing_stop = state["trailing_stop"]

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, object] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        for length, hist in self._hma_hist.items():
            hist.append(close)
        self._pma.update_raw(close)
        self._atr.handle_bar(bar)

        alignment = self._ma_alignment(close)
        self._alignment_hist.append(alignment)
        aligned_index = sum(self._alignment_hist)
        self._alignment_index_hist.append(aligned_index)
        raw_alignment_dir = self._direction_t(
            list(self._alignment_index_hist),
            int(self.config.dir_t_bars),
            int(self.config.dir_r_bars),
        )
        self._alignment_dir = (
            raw_alignment_dir if raw_alignment_dir != 0 else self._prev_alignment_dir
        )
        self._prev_alignment_dir = self._alignment_dir

        hl_value = self._high_low_value()
        self._hl_hist.append(hl_value)
        hl_index = sum(self._hl_hist)
        self._hl_index_hist.append(float(hl_index))
        raw_hl_dir = self._direction_t(
            list(self._hl_index_hist),
            int(self.config.dir_t_bars),
            int(self.config.dir_r_bars),
        )
        self._hl_dir = raw_hl_dir if raw_hl_dir != 0 else self._prev_hl_dir
        self._prev_hl_dir = self._hl_dir

        if self._pma.initialized:
            self._pma_hist.append(float(self._pma.value))
        if not self._atr.initialized or len(self._pma_hist) <= int(self.config.pma_shift):
            return None

        self._supertrend.update(high, low, close, float(self._atr.value))
        st_line = self._supertrend.line()
        if st_line is None:
            return None

        pine_dir = self._supertrend.pine_dir
        pma_now = self._pma_hist[-1]
        pma_shifted = self._pma_hist[-1 - int(self.config.pma_shift)]
        secondary_buy = pma_now > pma_shifted
        secondary_sell = pma_now < pma_shifted
        close_buy = pine_dir == 1
        close_sell = pine_dir == -1
        buy_filter = self._alignment_dir == 1 and self._hl_dir == 1
        sell_filter = self._alignment_dir == -1 and self._hl_dir == -1

        atr_val = float(self._atr.value)
        mult = float(self.config.supertrend_mult)
        rr = float(self.config.risk_reward)
        risk_free = False
        positions = (
            self.cache.positions_open(instrument_id=self.config.instrument_id)
            if trade and self.cache is not None
            else []
        )
        pos = positions[0] if positions else None
        avg = float(pos.avg_px_open) if pos is not None and pos.is_open else None
        if avg is not None and pos is not None:
            if pos.is_long:
                compound = avg + atr_val * mult * rr
                risk_free = st_line > compound
            elif pos.is_short:
                compound = avg - atr_val * mult * rr
                risk_free = st_line < compound

        if risk_free:
            trailing = st_line - 2.0 * atr_val if pine_dir == -1 else st_line + 2.0 * atr_val
        else:
            trailing = st_line

        if trade and pos is not None and pos.is_open and self._trailing_stop is not None:
            if pos.is_long and trailing < self._trailing_stop:
                trailing = self._trailing_stop
            elif pos.is_short and trailing > self._trailing_stop:
                trailing = self._trailing_stop
        if trade:
            self._trailing_stop = trailing

        buy_entry = buy_filter and secondary_buy and not close_buy and low > trailing
        sell_entry = sell_filter and secondary_sell and not close_sell and low < trailing

        if not trade:
            return None
        return {
            "buy_entry": buy_entry,
            "sell_entry": sell_entry,
            "close_buy": close_buy,
            "close_sell": close_sell,
            "risk_free": risk_free,
            "trailing_stop": trailing,
        }

    def _ma_alignment(self, close: float) -> float:
        mas: list[float] = []
        for length in (5, 10, 20, 30, 50, 100, 200):
            val = _hma(self._hma_hist[length], length, self._hma_diff[length])
            if val is None:
                return 0.0
            mas.append(val)
        m5, m10, m20, m30, m50, m100, m200 = mas
        upwards = close > m5 > m10 > m20 > m30 > m50 > m100 > m200
        downwards = close < m5 < m10 < m20 < m30 < m50 < m100 < m200
        if upwards:
            return 1.0
        if downwards:
            return -1.0
        if not self.config.include_partially_aligned:
            return 0.0
        score = 0
        score += 1 if close > m5 else 0
        score += 1 if m5 > m10 else 0
        score += 1 if m10 > m20 else 0
        score += 1 if m20 > m30 else 0
        score += 1 if m30 > m50 else 0
        score += 1 if m50 > m100 else 0
        score += 1 if m100 > m200 else 0
        if score > 5:
            return 0.5
        if score < 2:
            return -0.5
        if score > 3:
            return 0.25
        return -0.25

    def _high_low_value(self) -> int:
        period = int(self.config.high_low_period)
        if len(self._highs) < period or len(self._lows) < period:
            return 0
        if max(list(self._highs)[-period:]) == self._highs[-1]:
            return 1
        if min(list(self._lows)[-period:]) == self._lows[-1]:
            return -1
        return 0

    @staticmethod
    def _direction_t(series: list[float], t_bars: int, r_bars: int) -> int:
        if len(series) < max(t_bars, r_bars) + 1:
            return 0
        current = series[-1]
        comp_h = series[-1 - t_bars] if current > 0 else series[-1 - r_bars]
        comp_l = series[-1 - t_bars] if current < 0 else series[-1 - r_bars]
        if current > comp_h:
            return 1
        if current < comp_l:
            return -1
        return 0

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
            emit_order_sizing_rejection(strategy_slug="aligned_ma_hl_supertrend_compound", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="aligned_ma_hl_supertrend_compound", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        for hist in self._hma_hist.values():
            hist.clear()
        for hist in self._hma_diff.values():
            hist.clear()
        self._alignment_hist.clear()
        self._alignment_index_hist.clear()
        self._hl_hist.clear()
        self._hl_index_hist.clear()
        self._pma.reset()
        self._pma_hist.clear()
        self._atr.reset()
        self._supertrend.reset()
        self._trailing_stop = None
        self._alignment_dir = 0
        self._hl_dir = 0
        self._prev_alignment_dir = 0
        self._prev_hl_dir = 0
