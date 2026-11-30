from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "trendzone-dema-stoploss-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _TrendZone:
    """Trend Trader ret line from Pine (WMA ATR channel)."""

    def __init__(self, length: int, multiplier: float) -> None:
        self.length = length
        self.multiplier = multiplier
        self.tr_values: deque[float] = deque(maxlen=length)
        self.highs: deque[float] = deque(maxlen=length)
        self.lows: deque[float] = deque(maxlen=length)
        self.ret: float = 0.0
        self._prev_avg_tr: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        ready = len(self.tr_values) >= self.length
        if ready:
            weights = list(range(1, self.length + 1))
            wsum = sum(weights)
            avg_tr = sum(t * w for t, w in zip(self.tr_values, weights, strict=True)) / wsum
            highest_c = max(self.highs)
            lowest_c = min(self.lows)
            if self._prev_avg_tr is not None:
                hi_limit = self._prev_high - (self._prev_avg_tr * self.multiplier)
                lo_limit = self._prev_low + (self._prev_avg_tr * self.multiplier)
                if close > hi_limit and close > lo_limit:
                    self.ret = hi_limit
                elif close < lo_limit and close < hi_limit:
                    self.ret = lo_limit
            self._prev_avg_tr = avg_tr
            self._prev_high = highest_c
            self._prev_low = lowest_c

        self.tr_values.append(tr)
        self.highs.append(high)
        self.lows.append(low)
        if self._prev_avg_tr is None:
            return None
        return self.ret

    def reset(self) -> None:
        self.tr_values.clear()
        self.highs.clear()
        self.lows.clear()
        self.ret = 0.0
        self._prev_avg_tr = self._prev_high = self._prev_low = None


class _Dema:
    def __init__(self, length: int) -> None:
        self._e1 = ExponentialMovingAverage(length)
        self._e2 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._e1.update_raw(price)
        if not self._e1.initialized:
            return None
        self._e2.update_raw(self._e1.value)
        if not self._e2.initialized:
            return None
        return 2.0 * self._e1.value - self._e2.value

    @property
    def initialized(self) -> bool:
        return self._e2.initialized

    def reset(self) -> None:
        self._e1.reset()
        self._e2.reset()


class TrendzoneDemaStoplossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_length: PositiveInt = 1
    trend_multiplier: PositiveFloat = 4.0
    fast_period: PositiveInt = 1
    slow_period: PositiveInt = 2
    uptrend_fast_period: PositiveInt = 1
    uptrend_slow_period: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 2.0
    let_it_ride_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30
    hard_stop_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TrendzoneDemaStoplossLong(Strategy):
    """Trend-zone DEMA crossover long with banded equity stop.

    FMZ index 5342 (SuperTrend-with-Stop-Loss-Trailing-Strategy.md). Long-only:
    buy on ``crossover(demaSlow, demaFast)`` with uptrend-aware DEMA periods;
    close on crossunder, ``crossover(ret, close)``, or the Pine 2–3% equity
    panic-stop band. Source ``period: 2m`` unsupported on Binance →
    ``1-HOUR-LAST-EXTERNAL``; bar-count lengths rescaled ``×2/60`` with
    ``slow > fast`` minimums (12→1, 4→1, 31→2, 16→2); ``security()`` HTF DEMA
    omitted (same-bar DEMA).

    Changelog:
    - 2026-08-21: Rescale bar-count lengths for 2m→1h TF remap; panic stop uses
      strict ``> stop_pct`` to match Pine ``openprofit < -pct*equity``.
    - 2026-09-26 Strategy Refactor V3: opening orders go only through the shared managed
      capital-fraction decision with the Runtime exposure snapshot (the source
      account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
      The equity panic band reads Runtime current equity instead of the account
      balance. Because the source band does not stop losses beyond ``let_it_ride_pct``,
      the added ``hard_stop_pct`` (not in the source) closes when a completed bar low
      breaches that percentage below the actual average entry (``avg_px_open``). Both
      stops cancel orders and latch reduce-only closes until flat with nothing pending;
      a position without a strategy record is closed the same way.
    """

    def __init__(self, config: TrendzoneDemaStoplossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0 or not 0.1 <= config.let_it_ride_pct < 100.0:
            raise ValueError("stop_loss_pct and let_it_ride_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.hard_stop_pct < 100.0:
            raise ValueError("hard_stop_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._trend = _TrendZone(int(config.trend_length), float(config.trend_multiplier))
        self._dema_fast = _Dema(int(config.fast_period))
        self._dema_slow = _Dema(int(config.slow_period))
        self._dema_fast_ut = _Dema(int(config.uptrend_fast_period))
        self._dema_slow_ut = _Dema(int(config.uptrend_slow_period))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_ret: float | None = None
        self._prev_close: float | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy, sell, stoploss = signals
        close = bar.close.as_double()
        if is_long and stoploss:
            self._latch_exit(True)
            return
        if is_long and sell:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ret = self._trend.update(high, low, close)
        if ret is None:
            return None
        uptrend = close > ret
        if uptrend:
            fast = self._dema_fast_ut.update(close)
            slow = self._dema_slow_ut.update(close)
        else:
            fast = self._dema_fast.update(close)
            slow = self._dema_slow.update(close)
        if fast is None or slow is None:
            return None

        buy = sell = stoploss = False
        if trade and self._prev_fast is not None and self._prev_slow is not None:
            buy = _crossed_over(self._prev_slow, self._prev_fast, slow, fast)
            cross_sell = _crossed_under(self._prev_slow, self._prev_fast, slow, fast)
            ret_cross = (
                self._prev_ret is not None
                and self._prev_close is not None
                and _crossed_over(self._prev_ret, self._prev_close, ret, close)
            )
            stoploss = self._panic_stop(close)
            sell = self.portfolio.is_net_long(self.config.instrument_id) and (
                cross_sell or ret_cross
            ) and not stoploss

        self._prev_fast, self._prev_slow = fast, slow
        self._prev_ret = ret
        self._prev_close = close
        if not trade:
            return None
        return buy, sell, stoploss

    def _panic_stop(self, price: float) -> bool:
        if not self.portfolio.is_net_long(self.config.instrument_id) or self.instrument is None:
            return False
        equity = self._equity(price)
        if equity is None or equity <= 0.0:
            return False
        unrealized = float(self.portfolio.unrealized_pnl(self.config.instrument_id).as_double())
        loss_ratio = -unrealized / equity if unrealized < 0.0 else 0.0
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        ride_pct = float(self.config.let_it_ride_pct) / 100.0
        return loss_ratio > stop_pct and loss_ratio < ride_pct

    def _equity(self, price: float) -> float | None:
        """Runtime current equity for the source equity band (no account balance read)."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
        except OrderSizingError:
            return None
        return float(snapshot.current_equity)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.hard_stop_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self._trend.reset()
        self._dema_fast.reset()
        self._dema_slow.reset()
        self._dema_fast_ut.reset()
        self._dema_slow_ut.reset()
        self._prev_fast = self._prev_slow = self._prev_ret = self._prev_close = None
        self._exit_pending = False
