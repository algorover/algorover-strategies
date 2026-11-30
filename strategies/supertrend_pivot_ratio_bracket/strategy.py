from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-pivot-ratio-bracket"


class _ClassicSuperTrend:
    def __init__(self, multiplier: float) -> None:
        self._multiplier = multiplier
        self._prev_up = 0.0
        self._prev_dn = 0.0
        self._prev_close: float | None = None
        self._trend = 1
        self._initialized = False

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[bool, bool]:
        src = (high + low) / 2.0
        up = src - self._multiplier * atr
        dn = src + self._multiplier * atr
        if not self._initialized:
            self._prev_up, self._prev_dn = up, dn
            self._prev_close = close
            self._initialized = True
            return False, False
        up1, dn1, prior_trend = self._prev_up, self._prev_dn, self._trend
        prev_close = close if self._prev_close is None else self._prev_close
        if prev_close > up1:
            up = max(up, up1)
        if prev_close < dn1:
            dn = min(dn, dn1)
        if prior_trend == -1 and close > dn1:
            self._trend = 1
        elif prior_trend == 1 and close < up1:
            self._trend = -1
        self._prev_up, self._prev_dn, self._prev_close = up, dn, close
        buy = self._trend == 1 and prior_trend == -1
        sell = self._trend == -1 and prior_trend == 1
        return buy, sell

    def reset(self) -> None:
        self._prev_up = self._prev_dn = 0.0
        self._prev_close = None
        self._trend = 1
        self._initialized = False


@dataclass
class _PivotLevels:
    long_stop: float | None = None
    short_stop: float | None = None


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self.levels = _PivotLevels()

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        left_slice = highs[:center]
        right_slice = highs[center + 1 :]
        if highs[center] >= max(left_slice + right_slice):
            self.levels.short_stop = highs[center]
        left_slice = lows[:center]
        right_slice = lows[center + 1 :]
        if lows[center] <= min(left_slice + right_slice):
            self.levels.long_stop = lows[center]

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.levels = _PivotLevels()


class SupertrendPivotRatioBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    pivot_left: PositiveInt = 5
    pivot_right: PositiveInt = 5
    risk_reward_ratio: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendPivotRatioBracket(Strategy):
    """SuperTrend flips with pivot stop and 1:R take-profit brackets.

    FMZ index 3095 (Momentum-Breakout-Moving-Average-Trading-Strategy.md).
    Executable Pine: hl2 SuperTrend buy/sell flips, ``Close Position on New
    Entry`` enabled, stop type Last High/Low, take-profit Ratio 1:1. Heikin
    Ashi entry defaults off. Source ``period: 1d`` on BTC.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The pivot stop fixed at entry is the loss exit; bracket exits
    cancel open orders and close reduce-only, latched until flat with nothing pending.
    An open position without bracket state (for example after a restart) is closed
    through the same latch because the entry-time pivot stop cannot be rebuilt.

    Changelog 2026-08-13: logic review; entry directions match Pine flips.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: SupertrendPivotRatioBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._supertrend = _ClassicSuperTrend(float(config.atr_multiplier))
        self._pivots = _PivotTracker(int(config.pivot_left), int(config.pivot_right))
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        buy, sell = self._update(bar)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = (
            in_position
            and not self._exit_pending
            and self._bracket_hit(is_long=is_long, high=high, low=low)
        )
        if self._exit_pending or bracket_hit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not self._atr.initialized or self._has_pending():
            return
        if buy:
            side, same, opposite = OrderSide.BUY, is_long, is_short
        elif sell:
            side, same, opposite = OrderSide.SELL, is_short, is_long
        else:
            return
        stop, take_profit = self._bracket_levels(entry=close, side=side)
        if same:
            # Source re-anchors the brackets on a same-side flip without a new entry.
            self._stop_price, self._take_profit_price = stop, take_profit
            return
        entry = (side, close, stop, take_profit)
        if opposite:
            # Close the opposite position first; open only once actually flat.
            self._stop_price = self._take_profit_price = 0.0
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        if self._enter(side, price):
            self._stop_price = stop
            self._take_profit_price = take_profit

    def _bracket_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            # Open position without bracket state (e.g. after a restart): exit, never hold
            # unprotected.
            return True
        if is_long:
            stop_hit = low <= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
        else:
            stop_hit = high >= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return stop_hit or tp_hit

    def _bracket_levels(self, *, entry: float, side: OrderSide) -> tuple[float, float]:
        levels = self._pivots.levels
        ratio = float(self.config.risk_reward_ratio)
        if side == OrderSide.BUY:
            stop = levels.long_stop if levels.long_stop is not None else entry * 0.99
            risk = max(entry - stop, entry * 0.005)
            return stop, entry + risk * ratio
        stop = levels.short_stop if levels.short_stop is not None else entry * 1.01
        risk = max(stop - entry, entry * 0.005)
        return stop, entry - risk * ratio

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._pivots.update(high, low)
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            return False, False
        return self._supertrend.update(high, low, close, float(self._atr.value))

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
        self._atr.reset()
        self._supertrend.reset()
        self._pivots.reset()
        self._stop_price = self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
