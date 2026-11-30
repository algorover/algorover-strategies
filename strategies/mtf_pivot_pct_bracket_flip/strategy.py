from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        ph = highs[center] if highs[center] >= max(highs[:center] + highs[center + 1 :]) else None
        pl = lows[center] if lows[center] <= min(lows[:center] + lows[center + 1 :]) else None
        return ph, pl

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


STRATEGY_SLUG = "mtf-pivot-pct-bracket-flip"


class MtfPivotPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 4
    pivot_right: PositiveInt = 2
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.5
    trade_interval_minutes: PositiveInt = 1440
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfPivotPctBracketFlip(Strategy):
    """Pivot breakout with percent brackets and trade spacing.

    FMZ index 4037 (Multi-Timeframe-Pivot-Reversal-Strategy-with-Dynamic-Percentage-Based-
    Take-Profit-and-Stop-Loss-System.md). 2026-08-18 review: evaluate breakout while ``le``/
    ``se`` still armed, then clear on violation (matches Pine stop-entry timing). Pivot highs/lows arm breakout stops; take-profit
    and stop-loss are percent offsets from pivot price (1% / 0.5% defaults). Minimum
    1440-minute spacing between entries. Higher TF request uses same 1-hour bars as chart.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction``
    0.3 at leverage 1 replaces the source ``notional_fraction`` 0.3). An opposite
    breakout closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The pivot
    brackets are stored only once the entry is submitted; a bracket hit cancels open
    orders and latches reduce-only closing until flat with nothing pending. After a
    restart, missing bracket state is rebuilt from the position ``avg_px_open`` with the
    preset percentages; a net position without a strategy position record is closed
    through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch and restart bracket rebuild.
    """

    def __init__(self, config: MtfPivotPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0 < config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be above 0 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotTracker(int(config.pivot_left), int(config.pivot_right))
        self._hprice = 0.0
        self._lprice = 0.0
        self._le = False
        self._se = False
        self._last_trade_ns = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        # Pivot state does not depend on positions, so advancing first keeps the signals.
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        stop, take_profit = self._pivot_brackets(long=side == OrderSide.BUY)
        self._last_trade_ns = bar.ts_event
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop, take_profit)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, stop, take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop, take_profit)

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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        ph, pl = self._pivots.update(high, low)
        if ph is not None:
            self._hprice = ph
        if pl is not None:
            self._lprice = pl
        long_sig = short_sig = False
        if trade:
            interval_ns = int(self.config.trade_interval_minutes) * 60 * 1_000_000_000
            spaced = self._last_trade_ns == 0 or (bar.ts_event - self._last_trade_ns) >= interval_ns
            tick = self.instrument.price_increment.as_double() if self.instrument else 0.0
            le_active = self._le or ph is not None
            se_active = self._se or pl is not None
            long_sig = (
                spaced
                and le_active
                and self._hprice > 0.0
                and high >= self._hprice + tick
            )
            short_sig = (
                spaced
                and se_active
                and self._lprice > 0.0
                and low <= self._lprice - tick
            )
        if ph is not None:
            self._le = True
        elif self._le and high > self._hprice:
            self._le = False
        if pl is not None:
            self._se = True
        elif self._se and low < self._lprice:
            self._se = False
        return long_sig, short_sig

    def _pivot_brackets(self, *, long: bool) -> tuple[float, float]:
        """Return (stop, take_profit) measured from the pivot price, as in the source."""
        return self._brackets_from(self._hprice if long else self._lprice, long=long)

    def _brackets_from(self, base: float, *, long: bool) -> tuple[float, float]:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if long:
            return base * (1.0 - sl), base * (1.0 + tp)
        return base * (1.0 + sl), base * (1.0 - tp)

    def _restore_brackets(self, *, long: bool) -> bool:
        """Rebuild missing bracket state from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._stop_price, self._take_profit_price = self._brackets_from(entry, long=long)
        return True

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            if not self._restore_brackets(long=long):
                # Net position without a strategy position record: exit, never hold unprotected.
                return True
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._hprice = self._lprice = 0.0
        self._le = self._se = False
        self._last_trade_ns = 0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
