from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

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


STRATEGY_SLUG = "vegas-supertrend-enhanced-flip"


TradeDirection = Literal["Long", "Short", "Both"]
PositionSide = Literal[-1, 0, 1]


class WilderRma:
    """Pine-compatible Wilder smoothing with an SMA seed."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class DynamicVegasSuperTrend:
    """Vegas-width-adjusted SuperTrend from FMZ index 5185."""

    def __init__(
        self,
        atr_period: int,
        vegas_window: int,
        multiplier: float,
        volatility_adjustment: float,
    ) -> None:
        if vegas_window <= 0:
            raise ValueError("vegas_window must be positive")
        self._atr = WilderRma(atr_period)
        self._closes: deque[float] = deque(maxlen=vegas_window)
        self._vegas_window = vegas_window
        self._multiplier = multiplier
        self._volatility_adjustment = volatility_adjustment
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self.trend = 1
        self._prev_trend = 1
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return self.upper is not None and self.lower is not None

    @property
    def trend_changed(self) -> bool:
        return self.trend != self._prev_trend

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        atr = self._atr.update(true_range)
        self._closes.append(close)
        self._previous_close = close
        if atr is None or len(self._closes) < self._vegas_window:
            return None

        moving_average = sum(self._closes) / self._vegas_window
        if moving_average == 0.0:
            return None
        variance = sum((value - moving_average) ** 2 for value in self._closes) / self._vegas_window
        channel_width = 2.0 * sqrt(variance)
        adjusted_multiplier = self._multiplier + self._volatility_adjustment * (
            channel_width / moving_average
        )
        hlc3 = (high + low + close) / 3.0
        raw_upper = hlc3 - adjusted_multiplier * atr
        raw_lower = hlc3 + adjusted_multiplier * atr
        previous_upper = self._previous_upper if self._previous_upper is not None else raw_upper
        previous_lower = self._previous_lower if self._previous_lower is not None else raw_lower

        self._prev_trend = self.trend
        if close > previous_lower:
            self.trend = 1
        elif close < previous_upper:
            self.trend = -1
        self.upper = max(raw_upper, previous_upper) if self.trend == 1 else raw_upper
        self.lower = min(raw_lower, previous_lower) if self.trend == -1 else raw_lower
        self._previous_upper = self.upper
        self._previous_lower = self.lower
        return self.trend

    def reset(self) -> None:
        self._atr.reset()
        self._closes.clear()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self.trend = 1
        self._prev_trend = 1
        self.upper = None
        self.lower = None


def desired_position_side(trend: int, trade_direction: TradeDirection) -> PositionSide:
    if trend == 1 and trade_direction in ("Long", "Both"):
        return 1
    if trend == -1 and trade_direction in ("Short", "Both"):
        return -1
    return 0


class VegasSupertrendEnhancedFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_direction: TradeDirection = "Both"
    atr_period: PositiveInt = 10
    vegas_window: PositiveInt = 100
    supertrend_multiplier: float = 5.0
    volatility_adjustment: float = 5.0
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VegasSupertrendEnhancedFlip(Strategy):
    """Vegas channel adjusts SuperTrend multiplier; sticky trend stance with flip.

    FMZ index 5185 (维加斯超级趋势增强策略Vegas-SuperTrend-Enhanced-Strategy.md).
    Long when ``marketTrend == 1``, short when ``-1`` (Both default). Pine closes all
    positions when ``marketTrend != marketTrend[1]`` then re-enters; ported as direct
    flip to the new target side. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: VegasSupertrendEnhancedFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._indicator = DynamicVegasSuperTrend(
            atr_period=int(config.atr_period),
            vegas_window=int(config.vegas_window),
            multiplier=float(config.supertrend_multiplier),
            volatility_adjustment=float(config.volatility_adjustment),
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
        target = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if target is None or self._has_pending():
            return
        self._sync_to_target(int(target), bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> PositionSide | None:
        trend = self._indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if trend is None:
            return None
        target = desired_position_side(trend, self.config.trade_direction)
        if not trade:
            return target
        return target

    def _sync_to_target(self, target: PositionSide, price: float) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        current: PositionSide = 1 if is_long else (-1 if is_short else 0)
        if target == current:
            return
        entry: tuple[OrderSide, float] | None = None
        if target == 1:
            entry = (OrderSide.BUY, price)
        elif target == -1:
            entry = (OrderSide.SELL, price)
        if current != 0:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._enter(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._indicator.reset()
        self._exit_pending = False
        self._deferred_entry = None
