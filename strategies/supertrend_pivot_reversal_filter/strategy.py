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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-pivot-reversal-filter"


class _PineSupertrend:
    """Pine v5 ``ta.supertrend(factor, atrPeriod)`` with direction."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return direction

    def reset(self) -> None:
        self.__init__(self.atr_period, self.factor)


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._right = right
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


class SupertrendPivotReversalFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 6
    pivot_right: PositiveInt = 3
    atr_period: PositiveInt = 5
    atr_factor: PositiveFloat = 2.618
    stop_loss_pct: PositiveFloat = 0.20
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendPivotReversalFilter(Strategy):
    """Pivot reversal buy/sell stops filtered by SuperTrend direction.

    FMZ index 5359 (SuperTrend-Enhanced-Pivot-Reversal-Strategy.md). Pivot high/low
    state machines gate ``strategy.entry`` buy/sell stops when ``direction`` aligns;
    ``strategy.exit`` stop is pivot level ± ``stop_loss_pct`` (20%). Default
    ``tradeDirection=Both`` — Pine one-sided ``strategy.close`` rules omitted.
    Pine ``stop=hprice+mintick`` ported as market when ``high`` clears stop level.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The pivot ± ``stop_loss_pct`` stop fixed at entry is the loss
    exit; a stop hit cancels open orders and closes reduce-only, latched until flat with
    nothing pending. An open position without stop state (for example after a restart)
    is closed through the same latch because the entry pivot cannot be rebuilt.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop exit latch and restart protection.
    """

    def __init__(self, config: SupertrendPivotReversalFilterConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotTracker(int(config.pivot_left), int(config.pivot_right))
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.atr_factor))
        self._hprice = 0.0
        self._lprice = 0.0
        self._long_armed = False
        self._short_armed = False
        self._long_stop = 0.0
        self._short_stop = 0.0
        self._tick = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._tick = float(self.instrument.price_increment)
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = (
            in_position
            and not self._exit_pending
            and self._stop_breached(is_long=is_long, high=high, low=low)
        )
        direction = self._advance(bar, trade=False)
        if self._exit_pending or stop_hit:
            self._long_stop = self._short_stop = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if direction is None or self._has_pending():
            return
        pct = float(self.config.stop_loss_pct)
        if (
            self._long_armed
            and direction > 0
            and self.config.allow_long
            and high >= self._hprice + self._tick
            and not is_long
        ):
            entry = (OrderSide.BUY, close, self._hprice * (1.0 - pct))
        elif (
            self._short_armed
            and direction < 0
            and self.config.allow_short
            and low <= self._lprice - self._tick
            and not is_short
        ):
            entry = (OrderSide.SELL, close, self._lprice * (1.0 + pct))
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._long_stop = self._short_stop = 0.0
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float) -> None:
        if not self._enter(side, price):
            return
        if side == OrderSide.BUY:
            self._long_stop, self._short_stop = stop, 0.0
        else:
            self._long_stop, self._short_stop = 0.0, stop

    def _stop_breached(self, *, is_long: bool, high: float, low: float) -> bool:
        stop = self._long_stop if is_long else self._short_stop
        if stop <= 0.0:
            # Open position without stop state (e.g. after a restart): exit, never hold
            # unprotected.
            return True
        if is_long:
            return low <= stop
        return high >= stop

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        pivot_high, pivot_low = self._pivots.update(high, low)
        if pivot_high is not None:
            self._hprice = pivot_high
            self._long_armed = True
        elif self._long_armed and high > self._hprice:
            self._long_armed = False
        if pivot_low is not None:
            self._lprice = pivot_low
            self._short_armed = True
        elif self._short_armed and low < self._lprice:
            self._short_armed = False
        direction = self._supertrend.update(high, low, close)
        if not trade:
            return direction
        return direction

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._supertrend.reset()
        self._hprice = self._lprice = 0.0
        self._long_armed = self._short_armed = False
        self._long_stop = self._short_stop = 0.0
        self._exit_pending = False
        self._deferred_entry = None
