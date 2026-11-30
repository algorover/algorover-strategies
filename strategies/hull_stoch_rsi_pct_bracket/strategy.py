from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weights = range(1, self.period + 1)
        return sum(v * w for v, w in zip(self._values, weights, strict=True)) / sum(weights)


class _HmaStream:
    def __init__(self, period: int) -> None:
        half = max(1, period // 2)
        root = max(1, round(sqrt(period)))
        self._half = _WmaStream(half)
        self._full = _WmaStream(period)
        self._root = _WmaStream(root)

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


STRATEGY_SLUG = "hull-stoch-rsi-pct-bracket"


class HullStochRsiPctBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_length: PositiveInt = 180
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    stoch_upper: float = 88.0
    stoch_lower: float = 5.0
    stop_loss_pct: PositiveFloat = 0.7
    take_profit_pct: PositiveFloat = 2.1
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HullStochRsiPctBracket(Strategy):
    """Hull trend filter with Stoch RSI cross entries and percent brackets.

    FMZ index 5665 (霍尔指标与随机指标组合交易策略Hull-Moving-Average-and-Stochastic-RSI-Combination-Trading-Strategy.md).
    Long when ``HULL[0] > HULL[2]``, ``k < stoch_lower``, and ``crossover(k,d)``;
    short when ``HULL[0] < HULL[2]``, ``d > stoch_upper``, and ``crossover(d,k)``.
    Flat-only entries; SL/TP at Pine defaults (partial scale-outs merged to full exit).
    Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries require a flat account (no reversal order). The
    entry-anchored SL/TP bracket now latches: cancel open orders and keep closing
    reduce-only until flat with nothing pending, with no entry on that path. After a
    restart without recorded bracket prices the bracket is rebuilt from the cached
    position ``avg_px_open``; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart-safe
    bracket rebuild.
    """

    def __init__(self, config: HullStochRsiPctBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct <= 0:
            raise ValueError("take_profit_pct must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._hma = _HmaStream(int(config.hull_length))
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_length) + 5)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.smooth_k) + 2)
        self._k_hist: deque[float] = deque(maxlen=int(config.smooth_d) + 2)
        self._hull_hist: deque[float] = deque(maxlen=4)
        self._prev_k: float | None = None
        self._prev_d: float | None = None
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                self._advance(bar, trade=True)
                return
            is_long = is_short = False

        if is_long or is_short:
            if not self._ensure_brackets(is_long=is_long):
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                self._advance(bar, trade=True)
                return
            if is_long and (low <= self._stop_price or high >= self._take_profit_price):
                self._latch_exit(True)
                self._advance(bar, trade=True)
                return
            if is_short and (high >= self._stop_price or low <= self._take_profit_price):
                self._latch_exit(True)
                self._advance(bar, trade=True)
                return

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending() or not self.portfolio.is_flat(trade_id):
            return

        hull_bull, hull_bear, long_sig, short_sig = signals
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if long_sig and hull_bull and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + tp)
        elif short_sig and hull_bear and self.config.allow_short:
            self._enter(OrderSide.SELL, close)
            self._stop_price = close * (1.0 + sl)
            self._take_profit_price = close * (1.0 - tp)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        prev_k = self._prev_k
        prev_d = self._prev_d
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        rsi_pct = float(self._rsi.value) * 100.0
        self._rsi_hist.append(rsi_pct)
        stoch_len = int(self.config.stoch_length)
        if len(self._rsi_hist) >= stoch_len:
            window = list(self._rsi_hist)[-stoch_len:]
            lo, hi = min(window), max(window)
            raw = 50.0 if hi <= lo else 100.0 * (window[-1] - lo) / (hi - lo)
            self._raw_stoch.append(raw)
        smooth_k = int(self.config.smooth_k)
        if len(self._raw_stoch) < smooth_k:
            return None
        k = sum(list(self._raw_stoch)[-smooth_k:]) / smooth_k
        self._k_hist.append(k)
        smooth_d = int(self.config.smooth_d)
        if len(self._k_hist) < smooth_d:
            return None
        d = sum(list(self._k_hist)[-smooth_d:]) / smooth_d
        hull = self._hma.update(close)
        if hull is None:
            return None
        self._hull_hist.append(hull)
        if len(self._hull_hist) < 3:
            self._prev_k = k
            self._prev_d = d
            return None

        hull_bull = self._hull_hist[-1] > self._hull_hist[-3]
        hull_bear = self._hull_hist[-1] < self._hull_hist[-3]
        long_sig = short_sig = False
        if prev_k is not None and prev_d is not None and trade:
            long_sig = (
                k < float(self.config.stoch_lower)
                and _crossed_over(prev_k, prev_d, k, d)
            )
            short_sig = (
                d > float(self.config.stoch_upper)
                and _crossed_over(prev_d, prev_k, d, k)
            )
        self._prev_k = k
        self._prev_d = d
        if not trade:
            return None
        return hull_bull, hull_bear, long_sig, short_sig

    def _ensure_brackets(self, *, is_long: bool) -> bool:
        """Rebuild missing bracket prices from the cached average entry (e.g. after restart)."""
        if self._stop_price > 0.0 and self._take_profit_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if is_long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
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
        self._rsi.reset()
        self._hma = _HmaStream(int(self.config.hull_length))
        self._rsi_hist.clear()
        self._raw_stoch.clear()
        self._k_hist.clear()
        self._hull_hist.clear()
        self._prev_k = None
        self._prev_d = None
        self._clear_brackets()
        self._exit_pending = False
