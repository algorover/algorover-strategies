from __future__ import annotations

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "dynamic-dual-moving-average-crossover"


class SourceEma:
    """Calculate a Pine-compatible EMA and track full-period readiness."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None
        self.previous: float | None = None
        self._count = 0

    @property
    def initialized(self) -> bool:
        return self._count >= self.period

    def update(self, value: float) -> None:
        self.previous = self.value
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        self._count += 1

    def reset(self) -> None:
        self.value = None
        self.previous = None
        self._count = 0


def crossover_direction(
    *,
    previous_short: float,
    previous_long: float,
    current_short: float,
    current_long: float,
) -> int:
    """Return 1 for a bullish cross, -1 for a bearish cross, or 0."""
    if current_short > current_long and previous_short <= previous_long:
        return 1
    if current_short < current_long and previous_short >= previous_long:
        return -1
    return 0


def long_exit_prices(
    *,
    low: float,
    high: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[float, float]:
    """Return the source stop and limit prices for the current bar."""
    stop_price = low * (1.0 - stop_loss_percent / 100.0)
    limit_price = high * (1.0 + take_profit_percent / 100.0)
    return stop_price, limit_price


class DynamicDualMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 473268."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 9
    long_ema_period: PositiveInt = 21
    stop_loss_percent: PositiveFloat = 2.0
    take_profit_percent: PositiveFloat = 4.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0022322


class DynamicDualMovingAverageCrossoverStrategy(Strategy):
    """Daily EMA crossover strategy with the source's long-only exit bracket.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    crossover against an open position cancels orders and closes reduce-only
    first; the new side opens only once the strategy is flat with no working
    orders. The source long stop/limit exits use the actual position quantity.
    A percent stop from the actual average fill (``stop_loss_pct``, checked on
    completed bars, both sides) cancels orders and latches reduce-only closes
    until actually flat; it is migration-added because the short side has no
    source stop.
    """

    def __init__(self, config: DynamicDualMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.short_ema_period >= config.long_ema_period:
            raise ValueError("short_ema_period must be less than long_ema_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in (0, 100)")
        self.instrument: Instrument | None = None
        self.short_ema = SourceEma(config.short_ema_period)
        self.long_ema = SourceEma(config.long_ema_period)
        self._pending_long_exits: tuple[float, float] | None = None
        self._pending_reversal: tuple[int, float, tuple[float, float] | None] | None = None
        self._exit_pending = False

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
        close = bar.close.as_double()
        self.short_ema.update(close)
        self.long_ema.update(close)
        if not allow_orders:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(is_long, is_short)
            return
        if not self._indicators_ready():
            return

        assert self.short_ema.previous is not None
        assert self.short_ema.value is not None
        assert self.long_ema.previous is not None
        assert self.long_ema.value is not None
        direction = crossover_direction(
            previous_short=self.short_ema.previous,
            previous_long=self.long_ema.previous,
            current_short=self.short_ema.value,
            current_long=self.long_ema.value,
        )
        if direction != 0:
            exit_prices = None
            if direction > 0:
                exit_prices = long_exit_prices(
                    low=bar.low.as_double(),
                    high=bar.high.as_double(),
                    stop_loss_percent=float(self.config.stop_loss_percent),
                    take_profit_percent=float(self.config.take_profit_percent),
                )
            self._reverse_to(direction, close, long_exit_prices=exit_prices)
            return

        if is_long:
            self._replace_long_exits(
                low=bar.low.as_double(),
                high=bar.high.as_double(),
            )

    def _indicators_ready(self) -> bool:
        """Return whether both source EMAs have a current and prior value."""
        return (
            self.short_ema.initialized
            and self.long_ema.initialized
            and self.short_ema.previous is not None
            and self.long_ema.previous is not None
        )

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self._pending_long_exits = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    # --------------------------------------------------------------- openings

    def _reverse_to(
        self,
        direction: int,
        price: float,
        *,
        long_exit_prices: tuple[float, float] | None,
    ) -> None:
        """Close any opposite side reduce-only; open only once flat with no orders."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction > 0 and is_long) or (direction < 0 and is_short):
            return

        self.cancel_all_orders(self.config.instrument_id)
        self._pending_reversal = (direction, price, long_exit_prices)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(
        self,
        direction: int,
        price: float,
        long_exit_prices: tuple[float, float] | None,
    ) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
        )
        self._pending_long_exits = long_exit_prices
        self.submit_order(order)

    def _quantity(self, price: float) -> Quantity | None:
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

    # ------------------------------------------------------------------ events

    def on_order_filled(self, event) -> None:
        """Attach Buy protection immediately after its entry fills."""
        if (
            event.instrument_id == self.config.instrument_id
            and self._pending_long_exits is not None
            and not self._exit_pending
            and self.portfolio.is_net_long(self.config.instrument_id)
        ):
            stop_price, limit_price = self._pending_long_exits
            self._pending_long_exits = None
            self._submit_long_exits(stop_price=stop_price, limit_price=limit_price)

    def on_order_rejected(self, event) -> None:
        """Discard protection prepared for an entry that did not fill."""
        if event.instrument_id == self.config.instrument_id:
            self._pending_long_exits = None

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def on_position_closed(self, event) -> None:
        """Remove the sibling protective order after a long exit fills."""
        if event.instrument_id == self.config.instrument_id:
            self._pending_long_exits = None
            self.cancel_all_orders(self.config.instrument_id)
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    # ------------------------------------------------------------ long exits

    def _replace_long_exits(self, *, low: float, high: float) -> None:
        """Replace the Buy entry's dynamic stop-loss and take-profit orders."""
        assert self.instrument is not None
        stop_price, limit_price = long_exit_prices(
            low=low,
            high=high,
            stop_loss_percent=float(self.config.stop_loss_percent),
            take_profit_percent=float(self.config.take_profit_percent),
        )
        self.cancel_all_orders(self.config.instrument_id)
        self._submit_long_exits(stop_price=stop_price, limit_price=limit_price)

    def _submit_long_exits(self, *, stop_price: float, limit_price: float) -> None:
        """Submit the two reduce-only orders for the actual long position quantity."""
        assert self.instrument is not None
        positions = [position for position in self._open_positions() if position.is_long]
        if not positions:
            return
        quantity = positions[0].quantity
        try:
            trigger_price = self.instrument.make_price(stop_price)
            take_profit_price = self.instrument.make_price(limit_price)
        except ValueError:
            self.log.warning("Exit order violates instrument precision")
            return

        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=True,
        )
        take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            price=take_profit_price,
            reduce_only=True,
        )
        self.submit_order(stop_order)
        self.submit_order(take_profit_order)

    # --------------------------------------------------------------- lifecycle

    def on_stop(self) -> None:
        self._pending_reversal = None
        self._pending_long_exits = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.short_ema.reset()
        self.long_ema.reset()
        self._pending_long_exits = None
        self._pending_reversal = None
        self._exit_pending = False
