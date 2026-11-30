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


STRATEGY_SLUG = "dow-pivot-trend-bracket-flip"


class _PivotWindow:
    def __init__(self, lookback: int) -> None:
        self._lookback = lookback
        self._window = lookback * 2 + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._lookback
        pivot_high = (
            highs[center]
            if highs[center] >= max(highs[:center] + highs[center + 1 :])
            else None
        )
        pivot_low = (
            lows[center]
            if lows[center] <= min(lows[:center] + lows[center + 1 :])
            else None
        )
        return pivot_high, pivot_low

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class DowPivotTrendBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_lookback: PositiveInt = 1
    stop_loss_ticks: PositiveFloat = 100.0
    take_profit_ticks: PositiveFloat = 200.0
    use_stop_loss: bool = True
    use_take_profit: bool = True
    manual_trend_mode: str = "Auto"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DowPivotTrendBracketFlip(Strategy):
    """Dow Theory pivot HH/HL trend flip with tick bracket exits.

    FMZ index 5547 (Dow-Theory-Trend-Adaptive-Momentum-Strategy.md). Executable Pine confirms
    uptrend on higher high + higher low pivots and downtrend on lower high + lower low; entries
    on ``ta.change(trendDirection)`` with ``strategy.exit`` tick ``loss``/``profit``. Source
    ``period: 2m`` → ``1-HOUR-LAST-EXTERNAL``; ``pivotLookback=10`` remapped to ``1`` (2m→1h).
    Bracket distances use ``instrument.price_increment`` × tick counts at entry.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A trend flip closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source; always on,
    even with ``use_stop_loss`` disabled) closes when a completed bar breaches the
    percentage from the actual average entry price. Tick-bracket and percent-stop exits
    cancel open orders and latch reduce-only closes until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct backstop loss exit and exit latch.
    """

    def __init__(self, config: DowPivotTrendBracketFlipConfig) -> None:
        super().__init__(config)
        if config.manual_trend_mode not in ("Auto", "Long Only", "Short Only"):
            raise ValueError("manual_trend_mode must be Auto, Long Only, or Short Only")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotWindow(int(config.pivot_lookback))
        self._last_pivot_high: float | None = None
        self._prev_pivot_high: float | None = None
        self._last_pivot_low: float | None = None
        self._prev_pivot_low: float | None = None
        self._trend_direction = 0
        self._prev_trend_direction = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        changed_up, changed_down = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._bracket_hit(high, low, OrderSide.BUY if is_long else OrderSide.SELL)
            or self._stop_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending():
            return

        allow_long = self.config.manual_trend_mode in ("Auto", "Long Only")
        allow_short = self.config.manual_trend_mode in ("Auto", "Short Only")
        if changed_up and allow_long:
            side = OrderSide.BUY
        elif changed_down and allow_short:
            side = OrderSide.SELL
        else:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_bracket()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        pivot_high, pivot_low = self._pivots.update(bar.high.as_double(), bar.low.as_double())
        if pivot_high is not None and pivot_high != self._last_pivot_high:
            self._prev_pivot_high = self._last_pivot_high
            self._last_pivot_high = pivot_high
        if pivot_low is not None and pivot_low != self._last_pivot_low:
            self._prev_pivot_low = self._last_pivot_low
            self._last_pivot_low = pivot_low

        self._prev_trend_direction = self._trend_direction
        has_enough = (
            self._last_pivot_high is not None
            and self._prev_pivot_high is not None
            and self._last_pivot_low is not None
            and self._prev_pivot_low is not None
        )
        if has_enough:
            if (
                self._last_pivot_high > self._prev_pivot_high
                and self._last_pivot_low > self._prev_pivot_low
            ):
                self._trend_direction = 1
            elif (
                self._last_pivot_high < self._prev_pivot_high
                and self._last_pivot_low < self._prev_pivot_low
            ):
                self._trend_direction = -1

        changed_up = changed_down = False
        if trade and self._trend_direction != self._prev_trend_direction:
            changed_up = self._trend_direction == 1
            changed_down = self._trend_direction == -1
        return changed_up, changed_down

    def _bracket_hit(self, high: float, low: float, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            if self.config.use_stop_loss and self._stop_price > 0.0 and low <= self._stop_price:
                return True
            if self.config.use_take_profit and self._take_profit_price > 0.0 and high >= self._take_profit_price:
                return True
            return False
        if self.config.use_stop_loss and self._stop_price > 0.0 and high >= self._stop_price:
            return True
        if self.config.use_take_profit and self._take_profit_price > 0.0 and low <= self._take_profit_price:
            return True
        return False

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        tick = self.instrument.price_increment.as_double() if self.instrument else 0.0
        if tick <= 0.0:
            self._clear_bracket()
            return
        stop_ticks = float(self.config.stop_loss_ticks)
        tp_ticks = float(self.config.take_profit_ticks)
        if side == OrderSide.BUY:
            self._stop_price = price - stop_ticks * tick if self.config.use_stop_loss else 0.0
            self._take_profit_price = price + tp_ticks * tick if self.config.use_take_profit else 0.0
        else:
            self._stop_price = price + stop_ticks * tick if self.config.use_stop_loss else 0.0
            self._take_profit_price = price - tp_ticks * tick if self.config.use_take_profit else 0.0

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._pivots.reset()
        self._last_pivot_high = None
        self._prev_pivot_high = None
        self._last_pivot_low = None
        self._prev_pivot_low = None
        self._trend_direction = 0
        self._prev_trend_direction = 0
        self._clear_bracket()
