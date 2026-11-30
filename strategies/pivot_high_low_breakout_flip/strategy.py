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


STRATEGY_SLUG = "pivot-high-low-breakout-flip"


class _PivotWindow:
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
        ph = (
            highs[center]
            if highs[center] >= max(highs[:center] + highs[center + 1 :])
            else None
        )
        pl = (
            lows[center]
            if lows[center] <= min(lows[:center] + lows[center + 1 :])
            else None
        )
        return ph, pl

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class _StickyPivotLevels:
    def __init__(
        self,
        left_high: int,
        right_high: int,
        left_low: int,
        right_low: int,
    ) -> None:
        self._high_tracker = _PivotWindow(left_high, right_high)
        self._low_tracker = _PivotWindow(left_low, right_low)
        self.last_high: float | None = None
        self.last_low: float | None = None

    def update(self, high: float, low: float) -> None:
        pivot_high, _ = self._high_tracker.update(high, low)
        _, pivot_low = self._low_tracker.update(high, low)
        if pivot_high is not None:
            self.last_high = pivot_high
        if pivot_low is not None:
            self.last_low = pivot_low

    def reset(self) -> None:
        self._high_tracker.reset()
        self._low_tracker.reset()
        self.last_high = None
        self.last_low = None


class PivotHighLowBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left_high: PositiveInt = 3
    pivot_right_high: PositiveInt = 3
    pivot_left_low: PositiveInt = 3
    pivot_right_low: PositiveInt = 3
    order_direction: str = "long_only"
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotHighLowBreakoutFlip(Strategy):
    """Pivot high/low breakout flip using bar high and low touches.

    FMZ index 5119 (突破点回转策略Pivot-Point-Breakout-Strategy.md). Pine
    ``ta.pivothigh/pivotlow`` sticky levels; long when ``high > lastHigh``,
    short when ``low < lastLow``; default ``orderDirection=Long`` closes long
    on low break instead of flipping short. Source ``period: 2h`` maps to
    ``2-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: initial port.
    Changelog 2026-08-20: Pine entry blocks precede close blocks (REAL_BUG).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes reduce-only first;
    the entry opens only in ``on_position_closed`` once flat with nothing pending. When
    one bar breaks both pivots in ``long_short`` mode the source's net result is kept
    without the round trip: a long reverses to short, a short is closed, flat stays flat.
    The source exits are pivot breaks only, so ``stop_loss_pct`` closes when a completed
    bar breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: PivotHighLowBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_direction not in ("long_only", "short_only", "long_short"):
            raise ValueError("order_direction must be long_only, short_only, or long_short")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _StickyPivotLevels(
            int(config.pivot_left_high),
            int(config.pivot_right_high),
            int(config.pivot_left_low),
            int(config.pivot_right_low),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        signals = self._advance(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        need_close = False
        side = None
        if signals["enter_long"] and signals["enter_short"]:
            # long_short double break, source net result: long -> short, short -> flat.
            if is_long:
                side = OrderSide.SELL
            need_close = is_short
        elif signals["close_long"] and is_long:
            need_close = True
        elif signals["close_short"] and is_short:
            need_close = True
        elif signals["enter_long"] and not is_long:
            side = OrderSide.BUY
        elif signals["enter_short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            if need_close:
                self.close_all_positions(trade_id, reduce_only=True)
        elif is_long or is_short:
            # Close first; the entry opens only once the account is flat.
            self._flip(side, close)
        else:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._pivots.update(high, low)
        last_high = self._pivots.last_high
        last_low = self._pivots.last_low
        if last_high is None or last_low is None:
            return None
        if not trade:
            return None

        direction = self.config.order_direction
        high_break = high > last_high
        low_break = low < last_low
        return {
            "enter_long": high_break and direction != "short_only",
            "enter_short": low_break and direction != "long_only",
            "close_long": low_break and direction == "long_only",
            "close_short": high_break and direction == "short_only",
        }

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the open position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._exit_pending = False
        self._deferred_entry = None
