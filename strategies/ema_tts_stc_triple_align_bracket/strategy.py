from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value += alpha * (value - self.value)
        return self.value


class _SchaffTrendCycle:
    """Pine v5 STC from FMZ 4976 with AAA smoothing default 0.5."""

    def __init__(self, cycle_length: int, fast: int, slow: int, smooth: float) -> None:
        self._fast = _PineEma(fast)
        self._slow = _PineEma(slow)
        self._smooth = smooth
        self._macd_window: deque[float] = deque(maxlen=cycle_length)
        self._d_window: deque[float] = deque(maxlen=cycle_length)
        self._d_smooth: float | None = None
        self._stc_smooth: float | None = None
        self.value: float | None = None
        self._prev_value: float | None = None

    def update(self, close: float) -> float | None:
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        if fast is None or slow is None:
            return None
        macd = fast - slow
        self._macd_window.append(macd)
        if len(self._macd_window) < self._macd_window.maxlen:
            return None
        lo = min(self._macd_window)
        hi = max(self._macd_window)
        k = 0.0 if hi == lo else (macd - lo) / (hi - lo) * 100.0
        if self._d_smooth is None:
            self._d_smooth = k
        else:
            self._d_smooth += self._smooth * (k - self._d_smooth)
        self._d_window.append(self._d_smooth)
        if len(self._d_window) < self._d_window.maxlen:
            return None
        lo2 = min(self._d_window)
        hi2 = max(self._d_window)
        kd = 0.0 if hi2 == lo2 else (self._d_smooth - lo2) / (hi2 - lo2) * 100.0
        if self._stc_smooth is None:
            self._stc_smooth = kd
        else:
            self._stc_smooth += self._smooth * (kd - self._stc_smooth)
        self._prev_value = self.value
        self.value = self._stc_smooth
        return self.value

    @property
    def rising(self) -> bool:
        if self.value is None or self._prev_value is None:
            return False
        return self.value > self._prev_value


def _pine_wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = period * (period + 1) / 2.0
    return sum((i + 1) * v for i, v in enumerate(window)) / weights


def _true_range(high: float, low: float, prev_close: float | None) -> float:
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


STRATEGY_SLUG = "ema-tts-stc-triple-align-bracket"


class EmaTtsStcTripleAlignBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    tts_length: PositiveInt = 21
    tts_multiplier: PositiveFloat = 3.0
    stc_length: PositiveInt = 12
    stc_fast_length: PositiveInt = 26
    stc_slow_length: PositiveInt = 50
    stc_smooth: PositiveFloat = 0.5
    profit_pct: PositiveFloat = 0.1
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaTtsStcTripleAlignBracket(Strategy):
    """EMA200 + Trend Trader + STC alignment entry with symmetric bracket exits.

    FMZ index 4976 (短线跟踪趋势打压震荡策略EMA-Tracking-Trend-Suppressing-Oscillation-Strategy.md).
    Executable Pine: ``pos`` when EMA stance, TTS ``posTts``, and STC slope agree; enter
    only on ``pos`` change while flat. Bracket stop/limit from ``profit`` percent and
    prior lows/highs. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: bracket stop candidates use ``low[1]/low[2]`` and
    ``high[1]/high[2]`` (skip the entry bar already appended to rolling lows/highs).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries happen only while flat with no pending orders.
    The bracket is fixed at entry (stop at least ``profit_pct`` beyond the entry close,
    target symmetric). Bracket exits cancel open orders and close reduce-only through a
    latch until flat with nothing pending. After a restart without recorded bracket
    levels, the ``profit_pct`` bracket is rebuilt from the cache position ``avg_px_open``;
    a net position without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, latched bracket exits and
    restart bracket rebuild.
    """

    def __init__(self, config: EmaTtsStcTripleAlignBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.profit_pct < 100:
            raise ValueError("profit_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.tts_length)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._stc = _SchaffTrendCycle(
            int(config.stc_length),
            int(config.stc_fast_length),
            int(config.stc_slow_length),
            float(config.stc_smooth),
        )
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._trs: deque[float] = deque(maxlen=length)
        self._prev_close: float | None = None
        self._prev_highest: float | None = None
        self._prev_lowest: float | None = None
        self._prev_avg_tr: float | None = None
        self._ret: float | None = None
        self._pos_tts = 0
        self._pos = 0
        self._prev_pos = 0
        self._prev_lows: deque[float] = deque(maxlen=2)
        self._prev_highs: deque[float] = deque(maxlen=2)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        exit_hit = in_position and self._bracket_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        signal = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            in_position = False

        if signal is None or signal == 0 or in_position or self._has_pending():
            return
        close = bar.close.as_double()
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        if self._enter(side, close):
            self._set_brackets(bar, long=signal == 1, entry=close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._clear_brackets()
        return False

    def _rebuild_brackets(self, *, long: bool) -> bool:
        """Restart: rebuild the profit_pct bracket from the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        profit = float(self.config.profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - profit)
            self._take_profit_price = entry + (entry - self._stop_price)
        else:
            self._stop_price = entry * (1.0 + profit)
            self._take_profit_price = entry - (self._stop_price - entry)
        return True

    def _set_brackets(self, bar: Bar, *, long: bool, entry: float) -> None:
        profit = float(self.config.profit_pct) / 100.0
        low = bar.low.as_double()
        high = bar.high.as_double()
        lows = list(self._prev_lows)
        highs = list(self._prev_highs)
        if long:
            candidates = [entry * (1.0 - profit)]
            if len(lows) >= 2:
                candidates.append(lows[-2] * 0.9998)
            if len(lows) >= 3:
                candidates.append(lows[-3] * 0.9998)
            stop = min(candidates)
            self._stop_price = stop
            self._take_profit_price = entry + (entry - stop)
        else:
            candidates = [entry * (1.0 + profit)]
            if len(highs) >= 2:
                candidates.append(highs[-2] * 1.0002)
            if len(highs) >= 3:
                candidates.append(highs[-3] * 1.0002)
            stop = max(candidates)
            self._stop_price = stop
            self._take_profit_price = entry - (stop - entry)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            if not self._rebuild_brackets(long=long):
                # Net position without a strategy position record: exit, never hold unprotected.
                return True
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        self._ema.update_raw(close)
        stc_ready = self._stc.update(close) is not None

        hi_limit = None
        lo_limit = None
        if (
            self._prev_highest is not None
            and self._prev_lowest is not None
            and self._prev_avg_tr is not None
        ):
            offset = self._prev_avg_tr * float(self.config.tts_multiplier)
            hi_limit = self._prev_highest - offset
            lo_limit = self._prev_lowest + offset

        if hi_limit is not None and lo_limit is not None:
            if close > hi_limit and close > lo_limit:
                self._ret = hi_limit
            elif close < lo_limit and close < hi_limit:
                self._ret = lo_limit
            elif self._ret is None:
                self._ret = close
            if self._ret is not None:
                if close > self._ret:
                    self._pos_tts = 1
                elif close < self._ret:
                    self._pos_tts = -1

        if not self._ema.initialized or not stc_ready or self._ret is None:
            self._update_windows(high, low, close)
            return None

        pos_ema = -1 if close < float(self._ema.value) else 1
        pos_stc = 1 if self._stc.rising else -1
        if pos_ema == 1 and self._pos_tts == 1 and pos_stc == 1:
            self._pos = 1
        elif pos_ema == -1 and self._pos_tts == -1 and pos_stc == -1:
            self._pos = -1
        else:
            self._pos = 0

        signal = 0
        if trade:
            flat = not (
                self.portfolio.is_net_long(self.config.instrument_id)
                or self.portfolio.is_net_short(self.config.instrument_id)
            )
            if self._pos != self._prev_pos and flat:
                if self._pos == 1:
                    signal = 1
                elif self._pos == -1:
                    signal = -1

        self._prev_pos = self._pos
        self._update_windows(high, low, close)
        if not trade:
            return signal
        return signal

    def _update_windows(self, high: float, low: float, close: float) -> None:
        tr = _true_range(high, low, self._prev_close)
        self._trs.append(tr)
        self._highs.append(high)
        self._lows.append(low)
        self._prev_lows.append(low)
        self._prev_highs.append(high)
        length = int(self.config.tts_length)
        avg_tr = _pine_wma(self._trs, length)
        if avg_tr is not None and len(self._highs) >= length:
            self._prev_avg_tr = avg_tr
            self._prev_highest = max(self._highs)
            self._prev_lowest = min(self._lows)
        self._prev_close = close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._trs.clear()
        self._prev_lows.clear()
        self._prev_highs.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._prev_close = None
        self._prev_highest = None
        self._prev_lowest = None
        self._prev_avg_tr = None
        self._ret = None
        self._pos_tts = 0
        self._pos = 0
        self._prev_pos = 0
