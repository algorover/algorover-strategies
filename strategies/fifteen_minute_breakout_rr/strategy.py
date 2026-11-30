from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fifteen-minute-breakout-rr"


@dataclass(frozen=True)
class BreakoutSetup:
    """Direction, stop loss, and take profit after breaking the prior 15-minute range."""

    direction: str
    stop_price: float
    target_price: float


def breakout_setup(
    *,
    close: float,
    previous_high: float,
    previous_low: float,
    risk_reward_ratio: float,
) -> BreakoutSetup | None:
    """Reproduce closes beyond the prior high or low, using the opposite edge as the stop."""
    if previous_low > previous_high:
        raise ValueError("previous bar low cannot exceed high")
    if close > previous_high:
        risk = close - previous_low
        return BreakoutSetup(
            direction="LONG",
            stop_price=previous_low,
            target_price=close + risk_reward_ratio * risk,
        )
    if close < previous_low:
        risk = previous_high - close
        return BreakoutSetup(
            direction="SHORT",
            stop_price=previous_high,
            target_price=close - risk_reward_ratio * risk,
        )
    return None


class FifteenMinuteBreakoutRrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 488850 parameters preserving the source's default 1:3 risk-reward ratio."""

    instrument_id: InstrumentId
    bar_type: BarType
    risk_reward_ratio: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    warmup_days: PositiveInt = 1
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class FifteenMinuteBreakoutRr(Strategy):
    """Faithful migration of FMZ 488850 breakout logic on its 15-minute backtest interval.

    Managed runtime contract: one netting position opened by a market bracket
    (resting reduce-only stop-market at the prior bar's opposite extreme and a
    limit target) sized by the shared capital-fraction decision against the
    Runtime exposure snapshot. An opposite breakout only closes reduce-only; the
    new side needs a later signal while flat. A position without resting
    protective orders (e.g. after a restart or a rejected child order) cannot
    rebuild its range-based stop, so it is closed: cancel orders and latch
    reduce-only closes until actually flat with nothing pending.
    """

    def __init__(self, config: FifteenMinuteBreakoutRrConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        if config.bar_type.spec.timedelta != timedelta(minutes=15):
            raise ValueError("bar_type must use the source backtest's 15-minute bars")
        self.instrument: Instrument | None = None
        self.previous_high: float | None = None
        self.previous_low: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        """Calculate the signal from the closed prior range, then store the current range."""
        previous_high = self.previous_high
        previous_low = self.previous_low
        self.previous_high = bar.high.as_double()
        self.previous_low = bar.low.as_double()
        if previous_high is None or previous_low is None:
            return
        setup = breakout_setup(
            close=bar.close.as_double(),
            previous_high=previous_high,
            previous_low=previous_low,
            risk_reward_ratio=self.config.risk_reward_ratio,
        )
        if not allow_orders:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and not self._protection_orders()):
            self._run_exit_latch(in_position)
            return
        if setup is None or self._has_pending_orders():
            return
        if (setup.direction == "LONG" and is_long) or (setup.direction == "SHORT" and is_short):
            return
        if is_long or is_short:
            # Source strategy.entry reverses the net position; close first to avoid async order races.
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_bracket(setup, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        """Return whether the strategy has active orders."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _protection_orders(self) -> list:
        """Resting reduce-only bracket children (stop/target) for the open position."""
        instrument_id = self.config.instrument_id
        orders = list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))
        orders += list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id))
        return [order for order in orders if order.is_reduce_only]

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending_orders():
            self._exit_pending = False

    def _qty(self, price: float) -> Quantity | None:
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

    def _submit_bracket(self, setup: BreakoutSetup, price: float) -> None:
        """Submit a market breakout entry with the source strategy's OCO exits."""
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        side = OrderSide.BUY if setup.direction == "LONG" else OrderSide.SELL
        orders = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_order_type=OrderType.LIMIT,
            tp_price=self.instrument.make_price(setup.target_price),
            tp_post_only=False,
            sl_order_type=OrderType.STOP_MARKET,
            sl_trigger_price=self.instrument.make_price(setup.stop_price),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.previous_high = None
        self.previous_low = None
        self._exit_pending = False
