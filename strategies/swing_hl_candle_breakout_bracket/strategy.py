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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "swing-hl-candle-breakout-bracket"


class SwingHlCandleBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_swing: PositiveInt = 3
    long_swing: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SwingHlCandleBreakoutBracket(Strategy):
    """Swing high/low candle reversal entries with percent brackets.

    FMZ index 3421 (Breakout-Strategy-Based-on-Swing-Highs-and-Lows.md).
    Executable Pine: bullish engulfing-style long when ``Low3`` dips below prior
    ``Low50`` readings; bearish short on symmetric ``High3`` vs ``High50``. Entries
    only when flat. Pine ``strategy.exit`` loss/profit ticks (10/100) converted to
    ``stop_loss_pct``/``take_profit_pct`` preserving 1:10 R:R. Source ``period: 4h`` →
    ``4-HOUR-LAST-EXTERNAL``. Month/year filter omitted (90-day backtest window).
    ``notional_fraction`` replaces Pine default qty.
    Review 2026-08-14: ``lowest/highest(short_swing)`` includes current bar (append first).

    Changelog 2026-09-26 (Strategy Refactor V3): opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (replacing the account-balance ``notional_fraction``). The source percent bracket
    remains the loss exit; a bracket hit latches reduce-only closes until actually flat
    with no pending orders, so a same-bar re-entry after a bracket exit is skipped. After
    a restart a position with no recorded bracket gets it rebuilt from the actual average
    fill (``avg_px_open``); a position without a strategy record is closed. ``on_stop``
    cancels orders and closes reduce-only.
    """

    def __init__(self, config: SwingHlCandleBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        s = int(config.short_swing)
        l = int(config.long_swing)
        self._lows: deque[float] = deque(maxlen=l)
        self._highs: deque[float] = deque(maxlen=l)
        self._low50_history: deque[float] = deque(maxlen=4)
        self._high50_history: deque[float] = deque(maxlen=4)
        self._prev_open: float | None = None
        self._prev_close: float | None = None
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
            self._advance(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, allow_orders=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = (
            in_position
            and not self._exit_pending
            and (self._stop_price <= 0.0 or self._take_profit_price <= 0.0)
            and not self._restore_bracket(is_long=is_long)
        )
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if (is_long and self._bracket_hit(long=True, high=high, low=low)) or (
            is_short and self._bracket_hit(long=False, high=high, low=low)
        ):
            self._clear_brackets()
            self._latch_exit(True)
            return
        if not long_sig and not short_sig:
            return
        if is_long or is_short:
            return
        close = bar.close.as_double()
        stop_dist = close * float(self.config.stop_loss_pct) / 100.0
        tp_dist = close * float(self.config.take_profit_pct) / 100.0
        if long_sig:
            self._enter(OrderSide.BUY, close)
            self._stop_price = close - stop_dist
            self._take_profit_price = close + tp_dist
        elif short_sig:
            self._enter(OrderSide.SELL, close)
            self._stop_price = close + stop_dist
            self._take_profit_price = close - tp_dist

    def _lowest_n(self, n: int) -> float | None:
        if len(self._lows) < n:
            return None
        return min(list(self._lows)[-n:])

    def _highest_n(self, n: int) -> float | None:
        if len(self._highs) < n:
            return None
        return max(list(self._highs)[-n:])

    def _advance(self, bar: Bar, *, allow_orders: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._lows.append(low)
        self._highs.append(high)

        long_sig = short_sig = False
        if allow_orders and self._prev_open is not None and self._prev_close is not None:
            low3 = self._lowest_n(int(self.config.short_swing))
            high3 = self._highest_n(int(self.config.short_swing))
            low50_hist = list(self._low50_history)
            high50_hist = list(self._high50_history)
            if low3 is not None and len(low50_hist) >= 3:
                low_break = any(low3 < v for v in low50_hist[-3:])
                long_sig = (
                    self._prev_close < self._prev_open
                    and close > open_
                    and close > self._prev_open
                    and low_break
                )
            if high3 is not None and len(high50_hist) >= 3:
                high_break = any(high3 > v for v in high50_hist[-3:])
                short_sig = (
                    self._prev_close > self._prev_open
                    and close < open_
                    and close > self._prev_open
                    and high_break
                )
        low50 = self._lowest_n(int(self.config.long_swing))
        high50 = self._highest_n(int(self.config.long_swing))
        if low50 is not None:
            self._low50_history.append(low50)
        if high50 is not None:
            self._high50_history.append(high50)

        self._prev_open = open_
        self._prev_close = close
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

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
        if quantity is not None:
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

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _restore_bracket(self, *, is_long: bool) -> bool:
        """Rebuild a lost bracket (restart) from the actual average fill.

        Returns False for a net position without a strategy position record.
        """
        entry = self._entry_price()
        if entry is None:
            return False
        stop_dist = entry * float(self.config.stop_loss_pct) / 100.0
        tp_dist = entry * float(self.config.take_profit_pct) / 100.0
        if is_long:
            self._stop_price = entry - stop_dist
            self._take_profit_price = entry + tp_dist
        else:
            self._stop_price = entry + stop_dist
            self._take_profit_price = entry - tp_dist
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._lows.clear()
        self._highs.clear()
        self._low50_history.clear()
        self._high50_history.clear()
        self._prev_open = None
        self._prev_close = None
        self._clear_brackets()
