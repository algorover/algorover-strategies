from __future__ import annotations

from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-alligator-trend-strategy"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


SignalSide = Literal[-1, 0, 1]


class WilderRma:
    """Calculate Pine's running moving average with a simple-average seed."""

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


class SourceRsi:
    """Reproduce Pine v3 RSI using separate Wilder gain and loss averages."""

    def __init__(self, period: int) -> None:
        self._gains = WilderRma(period)
        self._losses = WilderRma(period)
        self._previous_close: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._previous_close is not None:
            change = close - self._previous_close
            gain = self._gains.update(max(change, 0.0))
            loss = self._losses.update(max(-change, 0.0))
            if gain is not None and loss is not None:
                if loss == 0.0:
                    self.value = 100.0
                elif gain == 0.0:
                    self.value = 0.0
                else:
                    self.value = 100.0 - 100.0 / (1.0 + gain / loss)
        self._previous_close = close

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._previous_close = None
        self.value = None


def source_signal(
    *,
    previous_jaw: float,
    jaw: float,
    previous_teeth: float,
    teeth: float,
    previous_lips: float,
    lips: float,
) -> SignalSide:
    """Return the source signal, with long precedence matching Pine execution."""
    if teeth > lips and previous_teeth <= previous_lips and jaw > teeth:
        return 1
    if teeth < lips and previous_teeth >= previous_lips and jaw < teeth:
        return -1
    return 0


class RsiAlligatorTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ 440337 defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    over_bought: float = 70.0
    over_sold: float = 30.0
    jaw_period: PositiveInt = 5
    jaw_offset: int = 0
    teeth_period: PositiveInt = 13
    teeth_offset: int = 0
    lips_period: PositiveInt = 34
    lips_offset: int = 0
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 90.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.025
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.03


class RsiAlligatorTrendStrategy(Strategy):
    """Long-only hourly RSI crossover strategy with protective exits.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot, replacing the source 25,000 USDT
    quote-quantity entry with ``order_fraction`` 0.025 of initial_capital x leverage 10 (the
    same 25,000 notional). The source reduce-only stop-market and take-profit orders from
    the actual average entry are kept. Restart protection: every live bar, a net long
    without an open or in-flight reduce-only stop gets its stop and target re-submitted from
    the cached position ``avg_px_open``; a short, a position without a single strategy
    position record, or an already crossed stop is closed through a reduce-only exit latch
    that blocks entries until flat with nothing pending.
    """

    def __init__(self, config: RsiAlligatorTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.jaw = SourceRsi(config.jaw_period)
        self.teeth = SourceRsi(config.teeth_period)
        self.lips = SourceRsi(config.lips_period)
        self._previous_values: tuple[float, float, float] | None = None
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
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if allow_orders and self._restart_guard(bar.close.as_double()):
            # Keep the indicators continuous while the exit latch completes.
            self._process_bar(bar, allow_orders=False)
            return
        self._process_bar(bar, allow_orders=allow_orders)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        previous = None
        if self.jaw.initialized and self.teeth.initialized and self.lips.initialized:
            assert self.jaw.value is not None
            assert self.teeth.value is not None
            assert self.lips.value is not None
            previous = (self.jaw.value, self.teeth.value, self.lips.value)

        close = bar.close.as_double()
        self.jaw.update(close)
        self.teeth.update(close)
        self.lips.update(close)
        if previous is not None:
            self._previous_values = previous
        if (
            not allow_orders
            or self._previous_values is None
            or not self.jaw.initialized
            or not self.teeth.initialized
            or not self.lips.initialized
        ):
            return

        assert self.jaw.value is not None
        assert self.teeth.value is not None
        assert self.lips.value is not None
        signal = source_signal(
            previous_jaw=self._previous_values[0],
            jaw=self.jaw.value,
            previous_teeth=self._previous_values[1],
            teeth=self.teeth.value,
            previous_lips=self._previous_values[2],
            lips=self.lips.value,
        )
        if signal == 1 and not self.portfolio.is_net_long(self.config.instrument_id):
            self._submit_long_entry(close)
        elif signal == -1 and self.portfolio.is_net_long(self.config.instrument_id):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _submit_long_entry(self, price: float) -> None:
        """Submit one managed market entry sized from the Runtime exposure snapshot."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id != self.config.instrument_id or event.signed_qty <= 0.0:
            return
        self._submit_protection(event.quantity, event.avg_px_open)

    def _submit_protection(self, quantity, entry_price: float) -> None:
        """Place reduce-only exits derived from the actual average entry price."""
        assert self.instrument is not None
        stop_price = entry_price * (1.0 - self.config.stop_loss_pct / 100.0)
        take_price = entry_price * (1.0 + self.config.take_profit_pct / 100.0)
        try:
            stop_trigger = self.instrument.make_price(stop_price)
            take_limit = self.instrument.make_price(take_price)
        except ValueError:
            self.log.warning("Protective exit prices violate instrument precision")
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=stop_trigger,
            reduce_only=True,
        )
        take_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            price=take_limit,
            reduce_only=True,
        )
        self.submit_order(stop_order)
        self.submit_order(take_order)

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)):
            return False
        if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return False
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if any(o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if not is_long or entry <= 0.0:
            # Long-only strategy: a short or unrecorded net position is closed, never held.
            return self._latch_exit()
        stop = entry * (100.0 - float(self.config.stop_loss_pct)) / 100.0
        if close <= stop:
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        self._submit_protection(positions[0].quantity, entry)
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self.cache.orders_open(
            instrument_id=instrument_id, strategy_id=self.id,
        ) or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.jaw.reset()
        self.teeth.reset()
        self.lips.reset()
        self._previous_values = None
