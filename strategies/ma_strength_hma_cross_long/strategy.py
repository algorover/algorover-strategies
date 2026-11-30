from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _wma_last(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def _pine_hma(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_len = max(1, round(sqrt(length)))
    if len(values) < length:
        return None
    raw_series: list[float] = []
    items = list(values)
    for end in range(length, len(items) + 1):
        segment = items[end - length : end]
        seg_deque: deque[float] = deque(segment, maxlen=length)
        wma_half = _wma_last(seg_deque, half)
        wma_full = _wma_last(seg_deque, length)
        if wma_half is None or wma_full is None:
            continue
        raw_series.append(2.0 * wma_half - wma_full)
    if len(raw_series) < sqrt_len:
        return None
    tail = deque(raw_series[-sqrt_len:], maxlen=sqrt_len)
    return _wma_last(tail, sqrt_len)


def _upward_score(
    close: float,
    ma5: float,
    ma10: float,
    ma20: float,
    ma30: float,
    ma50: float,
    ma100: float,
    ma200: float,
) -> float:
    score = 0.0
    if close > ma5:
        score += 1.10
    if ma5 > ma10:
        score += 1.10
    if ma10 > ma20:
        score += 1.10
    if ma20 > ma30:
        score += 1.10
    if ma30 > ma50:
        score += 1.15
    if ma50 > ma100:
        score += 1.20
    if ma100 > ma200:
        score += 1.25
    return score


STRATEGY_SLUG = "ma-strength-hma-cross-long"


class MaStrengthHmaCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 10
    index_ma_period: PositiveInt = 200
    trend_offset: PositiveInt = 1
    consider_trend_direction: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaStrengthHmaCrossLong(Strategy):
    """MA alignment strength sum crossed by its HMA for long entry/close.

    FMZ index 5583 (Quantitative-Strategy-of-MA-Strength-Trend-Tracking.md). Pine
    builds ``upwardScore`` from EMA 5–200 stack weights, ``upwardSum = sum(score,10)``,
    ``indexSma = hma(upwardSum,200)``; ``crossover`` with rising sum opens long,
    ``crossunder`` with falling sum closes (``tradeDirection=long``). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-21: index HMA final smoothing uses WMA (Pine ``ta.hma``),
    not SMA of the raw HMA series tail.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot
    (legacy ``notional_fraction`` 0.30 maps to ``order_fraction`` 0.30 at venue
    leverage 1).
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low breaches the percentage below the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending,
    with no entry on that path. A position without a strategy position record (for
    example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: MaStrengthHmaCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma5 = ExponentialMovingAverage(5)
        self._ma10 = ExponentialMovingAverage(10)
        self._ma20 = ExponentialMovingAverage(20)
        self._ma30 = ExponentialMovingAverage(30)
        self._ma50 = ExponentialMovingAverage(50)
        self._ma100 = ExponentialMovingAverage(100)
        self._ma200 = ExponentialMovingAverage(200)
        lb = int(config.lookback_period)
        self._score_window: deque[float] = deque(maxlen=lb)
        self._sum_history: deque[float] = deque(maxlen=int(config.index_ma_period) + 50)
        self._prev_sum: float | None = None
        self._prev_index: float | None = None
        self._offset_sum: float | None = None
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
        buy_sig, sell_sig = self._advance(bar, trade=True)
        self._trade(bar, buy_sig, sell_sig)

    def _trade(self, bar: Bar, entry_signal: bool, exit_signal: bool) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if self._has_pending():
            return
        if in_position:
            if is_long and exit_signal:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry_signal:
            self._enter(bar.close.as_double())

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
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Missing strategy position record or an unexpected short: exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _all_mas_ready(self) -> bool:
        return all(
            x.initialized
            for x in (
                self._ma5,
                self._ma10,
                self._ma20,
                self._ma30,
                self._ma50,
                self._ma100,
                self._ma200,
            )
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        del trade
        close = bar.close.as_double()
        for ma in (
            self._ma5,
            self._ma10,
            self._ma20,
            self._ma30,
            self._ma50,
            self._ma100,
            self._ma200,
        ):
            ma.update_raw(close)
        buy_sig = sell_sig = False
        if not self._all_mas_ready():
            return buy_sig, sell_sig
        score = _upward_score(
            close,
            float(self._ma5.value),
            float(self._ma10.value),
            float(self._ma20.value),
            float(self._ma30.value),
            float(self._ma50.value),
            float(self._ma100.value),
            float(self._ma200.value),
        )
        self._score_window.append(score)
        if len(self._score_window) < int(self.config.lookback_period):
            return buy_sig, sell_sig
        upward_sum = sum(self._score_window)
        prev_sum = self._prev_sum
        prev_index = self._prev_index
        offset_sum = self._offset_sum
        self._sum_history.append(upward_sum)
        index_ma = _pine_hma(self._sum_history, int(self.config.index_ma_period))
        if (
            index_ma is not None
            and prev_sum is not None
            and prev_index is not None
            and offset_sum is not None
        ):
            trend_ok_buy = upward_sum > offset_sum or not self.config.consider_trend_direction
            trend_ok_sell = upward_sum < offset_sum or not self.config.consider_trend_direction
            buy_sig = (
                _crossed_over(prev_sum, prev_index, upward_sum, index_ma) and trend_ok_buy
            )
            sell_sig = (
                _crossed_under(prev_sum, prev_index, upward_sum, index_ma) and trend_ok_sell
            )
        if int(self.config.trend_offset) <= 1:
            self._offset_sum = self._prev_sum
        self._prev_sum = upward_sum
        if index_ma is not None:
            self._prev_index = index_ma
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity


    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ma in (
            self._ma5,
            self._ma10,
            self._ma20,
            self._ma30,
            self._ma50,
            self._ma100,
            self._ma200,
        ):
            ma.reset()
        self._score_window.clear()
        self._sum_history.clear()
        self._prev_sum = None
        self._prev_index = None
        self._offset_sum = None
        self._exit_pending = False
