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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "multi-step-volatility-adjusted-dynamic-supertrend-strategy"
MIN_STOP_LOSS_PCT = 0.1


TradeDirection = Literal["Long", "Short", "Both"]
PositionSide = Literal[-1, 0, 1]


class WilderRma:
    """Calculate Pine-compatible Wilder smoothing with an SMA seed."""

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
    """Reproduce the source Vegas-width-adjusted SuperTrend state machine."""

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
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return self.upper is not None and self.lower is not None

    def update(self, high: float, low: float, close: float) -> int | None:
        """Update the indicator and return the current trend once fully warmed."""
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
        self.upper = None
        self.lower = None


def desired_position_side(trend: int, trade_direction: TradeDirection) -> PositionSide:
    """Map the source trend and direction choice to a net position target."""
    if trend == 1 and trade_direction in ("Long", "Both"):
        return 1
    if trend == -1 and trade_direction in ("Short", "Both"):
        return -1
    return 0


def take_profit_levels(
    entry_price: float,
    side: PositionSide,
    percentages: tuple[float, float, float, float],
    amounts: tuple[float, float, float, float],
    number_of_steps: int,
) -> list[tuple[float, float]]:
    """Return ordered price and quantity-percent pairs for active exit steps."""
    if side not in (-1, 1):
        return []
    sign = 1.0 if side == 1 else -1.0
    return [
        (entry_price * (1.0 + sign * percentages[index] / 100.0), amounts[index])
        for index in range(number_of_steps)
    ]


class MultiStepVolatilityAdjustedDynamicSuperTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 473406."""

    instrument_id: InstrumentId
    bar_type: BarType
    trade_direction: TradeDirection = "Both"
    atr_period: PositiveInt = 10
    vegas_window: PositiveInt = 100
    supertrend_multiplier: float = 5.0
    volatility_adjustment: float = 5.0
    use_take_profit: bool = True
    take_profit_percent_1: float = 3.0
    take_profit_percent_2: float = 6.0
    take_profit_percent_3: float = 12.0
    take_profit_percent_4: float = 21.0
    take_profit_amount_1: float = 25.0
    take_profit_amount_2: float = 20.0
    take_profit_amount_3: float = 10.0
    take_profit_amount_4: float = 15.0
    number_of_steps: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00223221
    trade_start_ns: PositiveInt = 1


class MultiStepVolatilityAdjustedDynamicSuperTrendStrategy(Strategy):
    """Trade both trend directions with the source's four staged limit exits.

    Managed runtime contract: the legacy fixed 1-unit order maps to a capital
    fraction (``order_fraction``) at the original venue leverage 10, sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. Staged
    take-profits are reduce-only limit orders. A trend reversal cancels them,
    closes the position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders, instead
    of one order sized for both legs. The source defines no loss exit; a percent
    stop from the actual average entry (``stop_loss_pct``) is checked on completed
    bars and latches: cancel open orders and keep closing reduce-only until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MultiStepVolatilityAdjustedDynamicSuperTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        if config.number_of_steps > 4:
            raise ValueError("number_of_steps must not exceed four")
        self.instrument: Instrument | None = None
        self.indicator = DynamicVegasSuperTrend(
            atr_period=config.atr_period,
            vegas_window=config.vegas_window,
            multiplier=config.supertrend_multiplier,
            volatility_adjustment=config.volatility_adjustment,
        )
        self._take_profit_side: PositionSide = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        trend = self._trend(bar)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            self._take_profit_side = 0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if trend is None:
            return

        current_side: PositionSide = 1 if is_long else (-1 if is_short else 0)
        target_side = desired_position_side(trend, self.config.trade_direction)
        if target_side != current_side:
            self.cancel_all_orders(trade_id)
            self._take_profit_side = 0
            if target_side == 0:
                self.close_all_positions(trade_id, reduce_only=True)
                return
            side = OrderSide.BUY if target_side == 1 else OrderSide.SELL
            # A reversal closes first and opens the new side only when flat.
            self._stage(side, bar.close.as_double(), opposite_open=current_side != 0)
            return
        self._ensure_take_profit_orders(current_side)

    def _trend(self, bar: Bar) -> int | None:
        return self.indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _position_state(self) -> tuple[PositionSide, float, float | None]:
        """Return net side, open quantity, and quantity-weighted entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0, 0.0, None
        side: PositionSide = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
        quantity = sum(position.quantity.as_double() for position in positions)
        if quantity <= 0.0:
            return 0, 0.0, None
        weighted_entry = sum(
            position.quantity.as_double() * float(position.avg_px_open) for position in positions
        ) / quantity
        return side, quantity, weighted_entry

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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

    def _ensure_take_profit_orders(self, side: PositionSide) -> None:
        if side == 0:
            self._take_profit_side = 0
            return
        if self._take_profit_side == side:
            return
        assert self.instrument is not None
        _, open_quantity, entry_price = self._position_state()
        if entry_price is None:
            return
        percentages = (
            self.config.take_profit_percent_1,
            self.config.take_profit_percent_2,
            self.config.take_profit_percent_3,
            self.config.take_profit_percent_4,
        )
        amounts = (
            self.config.take_profit_amount_1,
            self.config.take_profit_amount_2,
            self.config.take_profit_amount_3,
            self.config.take_profit_amount_4,
        )
        # The source declares useTakeProfit but never gates its exit calls with it.
        for price_value, quantity_percent in take_profit_levels(
            entry_price,
            side,
            percentages,
            amounts,
            self.config.number_of_steps,
        ):
            try:
                quantity = self.instrument.make_qty(
                    open_quantity * quantity_percent / 100.0,
                    round_down=True,
                )
                price = self.instrument.make_price(price_value)
            except ValueError:
                self.log.warning("Take-profit order violates instrument precision")
                continue
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if side == 1 else OrderSide.BUY,
                quantity=quantity,
                price=price,
                reduce_only=True,
            )
            self.submit_order(order)
        self._take_profit_side = side

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.indicator.reset()
        self._take_profit_side = 0
