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


STRATEGY_SLUG = "multi-ema-fib-extension-bracket-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_over_at_lag(fast: deque[float], slow: deque[float], lag: int) -> bool:
    fast_list = list(fast)
    slow_list = list(slow)
    idx = len(fast_list) - 1 - lag
    prev_idx = idx - 1
    if prev_idx < 0 or idx >= len(fast_list):
        return False
    return fast_list[prev_idx] <= slow_list[prev_idx] and fast_list[idx] > slow_list[idx]


class MultiEmaFibExtensionBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 15
    ema_mid_length: PositiveInt = 30
    ema_slow_length: PositiveInt = 90
    ema_gap_pct: PositiveFloat = 1.0
    swing_lookback: PositiveInt = 60
    stop_low_lookback: PositiveInt = 9
    cross_memory_bars: PositiveInt = 18
    cross_memory_bars_alt: PositiveInt = 12
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEmaFibExtensionBracketLong(Strategy):
    """Four-path EMA pullback entries with Fibonacci extension exits.

    FMZ index 4167 (Multi-EMA-Crossover-with-Fibonacci-Extension-Trend-Following-
    Strategy.md). Long-only with condition-specific stops and fib 0.618/0.786/1/1.618
    targets plus EMA-stack profit lock. Source ``period: 3h`` (Binance no 3h) →
    ``1-HOUR-LAST-EXTERNAL``; EMA lengths rescaled ×3 for equivalent lookback.
    Condition-2/4 crossover memory matches Pine lag semantics.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); a rejected opening clears the
    entry-path state. Condition 1 has no loss exit in the source and a restart loses the
    condition stops, so a ``stop_loss_pct`` stop from the actual average fill
    (``avg_px_open``) is checked on every completed bar low; it cancels open orders and
    closes reduce-only, latching until actually flat with nothing pending. A net position
    without a strategy position record, or an unexpected short, is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: MultiEmaFibExtensionBracketLongConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_mid = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        hist = max(int(config.cross_memory_bars), int(config.cross_memory_bars_alt)) + 3
        self._fast_hist: deque[float] = deque(maxlen=hist)
        self._mid_hist: deque[float] = deque(maxlen=hist)
        self._slow_hist: deque[float] = deque(maxlen=hist)
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback) + 3)
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback) + 3)
        self._bar_highs: deque[float] = deque(maxlen=5)
        self._order1 = False
        self._order2 = False
        self._order3 = False
        self._order4 = False
        self._entry_price = 0.0
        self._stop_level2 = 0.0
        self._stop_level3 = 0.0
        self._stop_level4 = 0.0
        self._fib_618 = 0.0
        self._fib_786 = 0.0
        self._fib_100 = 0.0
        self._fib_1618 = 0.0
        self._prev_low = 0.0
        self._prev_low2 = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        result = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(bar.low.as_double()))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if result is None:
            return
        enter, exit_sig = result
        if is_long and exit_sig:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_position()
            is_long = False
        if enter and not is_long and not self._has_pending():
            if not self._enter(OrderSide.BUY, bar.close.as_double()):
                self._clear_position()

    def _stop_hit(self, low: float) -> bool:
        position = self._strategy_position()
        if position is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _clear_exit_state(self) -> None:
        self._clear_position()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._bar_highs.append(high)
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)
        if not all(x.initialized for x in (self._ema_fast, self._ema_mid, self._ema_slow)):
            self._prev_low2 = self._prev_low
            self._prev_low = low
            return None
        if len(self._highs) < int(self.config.swing_lookback) or len(self._lows) < int(
            self.config.stop_low_lookback
        ):
            self._prev_low2 = self._prev_low
            self._prev_low = low
            return None

        ema5 = float(self._ema_fast.value)
        ema10 = float(self._ema_mid.value)
        ema30 = float(self._ema_slow.value)
        self._fast_hist.append(ema5)
        self._mid_hist.append(ema10)
        self._slow_hist.append(ema30)
        swing_low = min(list(self._lows)[-int(self.config.swing_lookback) :])
        swing_high = max(list(self._highs)[-int(self.config.swing_lookback) :])
        stop_low = min(list(self._lows)[-int(self.config.stop_low_lookback) :])
        gap = 1.0 + float(self.config.ema_gap_pct) / 100.0

        flat = not (self._order1 or self._order2 or self._order3 or self._order4)
        cond1 = (
            low <= ema30
            and close > ema30
            and ema10 > ema5
            and ema30 * gap < ema5
        )
        cond2 = (
            len(self._fast_hist) >= 2
            and _crossed_over(
                list(self._fast_hist)[-2],
                list(self._slow_hist)[-2],
                ema5,
                ema30,
            )
            and any(
                _crossed_over_at_lag(self._slow_hist, self._fast_hist, lag)
                for lag in range(1, int(self.config.cross_memory_bars) + 1)
            )
        )
        cond3 = (
            len(self._bar_highs) >= 3
            and len(self._fast_hist) >= 3
            and list(self._bar_highs)[-3] < list(self._fast_hist)[-3]
            and list(self._bar_highs)[-2] < list(self._fast_hist)[-2]
            and ema5 < ema10 < ema30
            and list(self._bar_highs)[-2] < close
        )
        cond4 = (
            len(self._mid_hist) >= 2
            and _crossed_over(
                list(self._mid_hist)[-2],
                list(self._slow_hist)[-2],
                ema10,
                ema30,
            )
            and (
                _crossed_over_at_lag(self._fast_hist, self._slow_hist, 0)
                or _crossed_over_at_lag(self._fast_hist, self._slow_hist, 1)
                or _crossed_over_at_lag(self._mid_hist, self._slow_hist, 2)
                or _crossed_over_at_lag(self._mid_hist, self._slow_hist, 3)
            )
            and list(self._mid_hist)[-2] < ema10
            and list(self._fast_hist)[-2] < ema5
        )

        enter = False
        if trade and flat:
            if cond1:
                self._order1 = True
                enter = True
                self._set_fibs(low, swing_high, swing_low)
            elif cond2:
                self._order2 = True
                enter = True
                self._stop_level2 = stop_low
                self._set_fibs(low, swing_high, swing_low)
            elif cond3:
                self._order3 = True
                enter = True
                self._stop_level3 = stop_low
                self._set_fibs(low, swing_high, swing_low)
            elif cond4:
                self._order4 = True
                enter = True
                self._stop_level4 = stop_low
                self._set_fibs(low, swing_high, swing_low)
            if enter:
                self._entry_price = close

        exit_sig = False
        if trade and self._entry_price > 0.0:
            if (
                self._order1
                and len(self._mid_hist) >= 2
                and len(self._slow_hist) >= 2
                and _crossed_over(
                    list(self._slow_hist)[-2],
                    list(self._mid_hist)[-2],
                    ema30,
                    ema10,
                )
            ):
                exit_sig = True
            if self._order2 and close < self._stop_level2:
                exit_sig = True
            if self._order3 and close < self._stop_level3:
                exit_sig = True
            if self._order4 and close < self._stop_level4:
                exit_sig = True
            if (
                len(self._fast_hist) >= 2
                and self._prev_low > list(self._fast_hist)[-2]
                and low > ema5
                and ema5 > ema10 > ema30
            ):
                exit_sig = True
            if self._fib_618 > 0.0 and high >= self._fib_618 and close <= self._fib_618:
                exit_sig = True
            if self._fib_786 > 0.0 and high >= self._fib_786 and close < self._fib_786:
                exit_sig = True
            if self._fib_100 > 0.0 and high >= self._fib_100 and close < self._fib_100:
                exit_sig = True
            if self._fib_1618 > 0.0 and high >= self._fib_1618:
                exit_sig = True
            if exit_sig:
                self._clear_position()

        self._prev_low2 = self._prev_low
        self._prev_low = low
        if not trade:
            return False, False
        return enter, exit_sig

    def _set_fibs(self, entry_low: float, swing_high: float, swing_low: float) -> None:
        span = swing_high - swing_low
        self._fib_618 = entry_low + span * 0.618
        self._fib_786 = entry_low + span * 0.786
        self._fib_100 = entry_low + span * 1.0
        self._fib_1618 = entry_low + span * 1.618

    def _clear_position(self) -> None:
        self._order1 = False
        self._order2 = False
        self._order3 = False
        self._order4 = False
        self._entry_price = 0.0
        self._stop_level2 = 0.0
        self._stop_level3 = 0.0
        self._stop_level4 = 0.0
        self._fib_618 = 0.0
        self._fib_786 = 0.0
        self._fib_100 = 0.0
        self._fib_1618 = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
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
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._fast_hist.clear()
        self._mid_hist.clear()
        self._slow_hist.clear()
        self._highs.clear()
        self._lows.clear()
        self._bar_highs.clear()
        self._clear_position()
        self._prev_low = 0.0
        self._prev_low2 = 0.0
        self._exit_pending = False
