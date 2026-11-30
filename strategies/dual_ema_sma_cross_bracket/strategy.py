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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def _crossed_over_recent(
    fast_hist: deque[float],
    slow_hist: deque[float],
    max_lag: int = 3,
) -> bool:
    for lag in range(max_lag + 1):
        idx = lag
        prev_idx = lag + 1
        if prev_idx >= len(fast_hist) or idx >= len(fast_hist):
            continue
        prev_fast = fast_hist[prev_idx]
        prev_slow = slow_hist[prev_idx]
        curr_fast = fast_hist[idx]
        curr_slow = slow_hist[idx]
        if prev_fast <= prev_slow and curr_fast > curr_slow:
            return True
    return False


def _crossed_under_recent(
    fast_hist: deque[float],
    slow_hist: deque[float],
    max_lag: int = 3,
) -> bool:
    for lag in range(max_lag + 1):
        idx = lag
        prev_idx = lag + 1
        if prev_idx >= len(fast_hist) or idx >= len(fast_hist):
            continue
        prev_fast = fast_hist[prev_idx]
        prev_slow = slow_hist[prev_idx]
        curr_fast = fast_hist[idx]
        curr_slow = slow_hist[idx]
        if prev_fast >= prev_slow and curr_fast < curr_slow:
            return True
    return False


STRATEGY_SLUG = "dual-ema-sma-cross-bracket"


class DualEmaSmaCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 8
    mid_ema_length: PositiveInt = 21
    slow_sma_length: PositiveInt = 50
    anchor_sma_length: PositiveInt = 200
    bracket_pct: PositiveFloat = 8.0
    cross_lookback_bars: PositiveInt = 3
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualEmaSmaCrossBracket(Strategy):
    """Dual EMA/SMA cross confirmation with open-scaled brackets.

    FMZ index 3166 (基于双均线金叉死叉策略Dual-Moving-Average-Crossover-Strategy.md).
    Pine: EMA(8)/EMA(21) vs SMA(50)/SMA(200) with up-to-3-bar cross memory;
  long when EMA21>SMA50 and fast crosses SMA50 or SMA200; symmetric short.
    Brackets: TP at avg +/- open*8%, SL at avg*(1±8%). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    2026-08-13: Refresh brackets each bar from ``position_avg_price`` and
    current open, matching Pine ``strategy.exit`` re-posting every bar.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A bracket
    hit (the source percent stop or target from the actual average fill)
    cancels orders and latches reduce-only closes until actually flat with no
    working orders. A reversal closes reduce-only first and opens only once
    flat with no working orders.
    """

    def __init__(self, config: DualEmaSmaCrossBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.bracket_pct < 100.0:
            raise ValueError("bracket_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._ema_mid = ExponentialMovingAverage(int(config.mid_ema_length))
        self._sma_slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._sma_anchor = SimpleMovingAverage(int(config.anchor_sma_length))
        hist_len = int(config.cross_lookback_bars) + 2
        self._fast_hist: deque[float] = deque(maxlen=hist_len)
        self._slow_hist: deque[float] = deque(maxlen=hist_len)
        self._anchor_hist: deque[float] = deque(maxlen=hist_len)
        self._take_profit_price = 0.0
        self._stop_price = 0.0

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A reversal that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        pct = float(self.config.bracket_pct) / 100.0
        if is_long:
            self._refresh_brackets(open_=open_, pct=pct, long=True)
            if self._bracket_hit(long=True, high=high, low=low):
                self._exit_pending = True
                self._clear_brackets()
        elif is_short:
            self._refresh_brackets(open_=open_, pct=pct, long=False)
            if self._bracket_hit(long=False, high=high, low=low):
                self._exit_pending = True
                self._clear_brackets()

        ema_fast, ema_mid, sma_slow, sma_anchor = self._advance(close)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if ema_mid is None or sma_slow is None or ema_fast is None or sma_anchor is None:
            return
        if self._has_pending():
            return

        lag = int(self.config.cross_lookback_bars)
        cross_slow = _crossed_over_recent(self._fast_hist, self._slow_hist, lag)
        cross_anchor = _crossed_over_recent(self._fast_hist, self._anchor_hist, lag)
        crossunder_slow = _crossed_under_recent(self._fast_hist, self._slow_hist, lag)
        crossunder_anchor = _crossed_under_recent(self._fast_hist, self._anchor_hist, lag)

        long_sig = ema_mid > sma_slow and (cross_anchor or cross_slow)
        short_sig = ema_mid < sma_slow and (crossunder_anchor or crossunder_slow)
        if long_sig and not is_long:
            if is_short:
                self._clear_brackets()
                self._reverse(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
            self._refresh_brackets(open_=open_, pct=pct, long=True, fallback_entry=close)
        elif short_sig and not is_short:
            if is_long:
                self._clear_brackets()
                self._reverse(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)
            self._refresh_brackets(open_=open_, pct=pct, long=False, fallback_entry=close)

    def _advance(self, close: float) -> tuple[float | None, float | None, float | None, float | None]:
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._sma_slow.update_raw(close)
        self._sma_anchor.update_raw(close)
        if not all(
            ind.initialized
            for ind in (self._ema_fast, self._ema_mid, self._sma_slow, self._sma_anchor)
        ):
            return None, None, None, None
        fast = float(self._ema_fast.value)
        slow = float(self._sma_slow.value)
        anchor = float(self._sma_anchor.value)
        self._fast_hist.appendleft(fast)
        self._slow_hist.appendleft(slow)
        self._anchor_hist.appendleft(anchor)
        return fast, float(self._ema_mid.value), slow, anchor

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._take_profit_price <= 0.0 or self._stop_price <= 0.0:
            return False
        if long:
            return high >= self._take_profit_price or low <= self._stop_price
        return low <= self._take_profit_price or high >= self._stop_price

    def _clear_brackets(self) -> None:
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _refresh_brackets(
        self,
        *,
        open_: float,
        pct: float,
        long: bool,
        fallback_entry: float | None = None,
    ) -> None:
        avg = self._average_entry()
        if avg is None or avg <= 0.0:
            avg = fallback_entry
        if avg is None or avg <= 0.0:
            self._clear_brackets()
            return
        if long:
            self._take_profit_price = avg + open_ * pct
            self._stop_price = avg * (1.0 - pct)
        else:
            self._take_profit_price = avg - open_ * pct
            self._stop_price = avg * (1.0 + pct)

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

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        assert self.instrument is not None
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

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        side, price = pending
        self._enter(side, price)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._sma_slow.reset()
        self._sma_anchor.reset()
        self._fast_hist.clear()
        self._slow_hist.clear()
        self._anchor_hist.clear()
        self._take_profit_price = 0.0
        self._stop_price = 0.0
        self._exit_pending = False
        self._pending_entry = None
