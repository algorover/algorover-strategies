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
from nautilus_trader.indicators import AverageTrueRange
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


def _blackflag_fts(highs: list[float], lows: list[float]) -> float:
    up = sum(high - low for high, low in zip(highs, lows, strict=True))
    down = up
    if down == 0.0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + (up / down)))


STRATEGY_SLUG = "ema-blackflag-fts-multi-bracket-long"


class EmaBlackflagFtsMultiBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fts_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    fast_ema_length: PositiveInt = 12
    slow_ema_length: PositiveInt = 26
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaBlackflagFtsMultiBracketLong(Strategy):
    """EMA crossover long with Blackflag FTS filter and tiered ATR exits.

    FMZ index 4878 (Fisher-Turnaround-EMA-Multi-Take-Profit-and-Multi-Stop-Strategy.md).
    Long on EMA(12) crossing above EMA(26) while the Blackflag FTS line is above
    zero. Exit on EMA crossunder, FTS below zero, breakeven stop at entry, or
    partial take profits at 2× and 3× ATR (stop moves to entry after the first
    target). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Review 2026-08-20:
    Pine ``strategy.exit`` uses ``loss=close`` (entry), not ``close - atr``;
    second take-profit checked before the first on the same bar.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot; one long position at a time. Full exits
    (signal, entry stop, second target) cancel open orders and close reduce-only,
    latching until actually flat with nothing pending; the first-target partial
    close is sized from the actual position. A long found without recorded
    levels (restart/external) rebuilds the entry stop at ``avg_px_open`` and the
    ATR targets from it.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    restart stop rebuild.
    """

    def __init__(self, config: EmaBlackflagFtsMultiBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._highs: deque[float] = deque(maxlen=int(config.fts_length))
        self._lows: deque[float] = deque(maxlen=int(config.fts_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._tp1_hit = False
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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        buy, sell = signals
        is_long = self.portfolio.is_net_long(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long:
            if self._stop_price <= 0.0:
                self._rebuild_levels()
            if self._manage_exit(bar, sell=sell):
                return
        if self._has_pending() or self.portfolio.is_net_long(trade_id):
            return
        if buy:
            close = bar.close.as_double()
            atr = float(self._atr.value)
            self._entry_price = close
            self._stop_price = close
            self._tp1 = close + 2.0 * atr
            self._tp2 = close + 3.0 * atr
            self._tp1_hit = False
            self._open_long(close)

    def _rebuild_levels(self) -> None:
        """Restart/external long: stop at the actual average fill, ATR targets from it."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        atr = float(self._atr.value) if self._atr.initialized else 0.0
        self._entry_price = entry
        self._stop_price = entry
        self._tp1 = entry + 2.0 * atr if atr > 0.0 else 0.0
        self._tp2 = entry + 3.0 * atr if atr > 0.0 else 0.0
        self._tp1_hit = False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.update_raw(high, low, close)
        if (
            not self._fast.initialized
            or not self._slow.initialized
            or not self._atr.initialized
            or len(self._highs) < self.config.fts_length
        ):
            return None
        fast = float(self._fast.value)
        slow = float(self._slow.value)
        fts = _blackflag_fts(list(self._highs), list(self._lows))
        buy = False
        sell = False
        if trade and self._prev_fast is not None and self._prev_slow is not None:
            buy = _crossed_over(self._prev_fast, self._prev_slow, fast, slow) and fts > 0.0
            sell = _crossed_under(self._prev_fast, self._prev_slow, fast, slow) or fts < 0.0
        self._prev_fast = fast
        self._prev_slow = slow
        if not trade:
            return None
        return buy, sell

    def _open_long(self, price: float) -> None:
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

    def _manage_exit(self, bar: Bar, *, sell: bool) -> bool:
        """Return True when a full exit latched; the first target closes half."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        if (
            sell
            or self._stop_price <= 0.0
            or low <= self._stop_price
            or (self._tp2 > 0.0 and high >= self._tp2)
        ):
            self._reset_trade()
            return self._latch_exit(True)
        if not self._tp1_hit and self._tp1 > 0.0 and high >= self._tp1:
            self._tp1_hit = True
            self._stop_price = self._entry_price
            self._reduce_fraction(0.5)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reduce_fraction(self, fraction: float) -> None:
        assert self.instrument is not None
        trade_id = self.config.instrument_id
        # ``portfolio.net_position`` is a signed Decimal quantity; this long-only exit reduces longs.
        net = float(self.portfolio.net_position(trade_id))
        if net <= 0.0:
            return
        qty = net * fraction
        if qty <= 0.0:
            return
        try:
            reduce_qty = self.instrument.make_qty(qty, round_down=True)
        except ValueError:
            return
        if reduce_qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=trade_id,
                order_side=OrderSide.SELL,
                quantity=reduce_qty,
                reduce_only=True,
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reset_trade(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._tp1_hit = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._reset_trade()
        self._exit_pending = False
