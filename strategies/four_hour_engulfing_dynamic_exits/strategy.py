from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "four-hour-engulfing-dynamic-exits"


@dataclass(frozen=True)
class Candle:
    """A closed bar retaining only prices used by the FMZ signal."""

    open: float
    close: float


@dataclass(frozen=True)
class TradeSetup:
    """Pattern result with side and signal-close-based take-profit and stop-loss prices."""

    direction: str
    stop_price: float
    target_price: float


def calculate_trade_setup(
    previous: Candle,
    current: Candle,
    *,
    tp_multiplier: float,
    sl_ticks: int,
    tick_size: float,
) -> TradeSetup | None:
    """Reproduce each Pine condition, returning ``None`` without an engulfing signal."""
    bullish_engulfing = (
        current.close > previous.open
        and current.open < previous.close
        and current.open <= previous.open
        and current.close >= previous.close
    )
    bearish_engulfing = (
        current.close < previous.open
        and current.open > previous.close
        and current.open >= previous.open
        and current.close <= previous.close
    )
    stop_distance = sl_ticks * tick_size
    if bullish_engulfing:
        return TradeSetup(
            direction="LONG",
            stop_price=current.close - stop_distance,
            target_price=current.close + (current.close - current.open) * tp_multiplier,
        )
    if bearish_engulfing:
        return TradeSetup(
            direction="SHORT",
            stop_price=current.close + stop_distance,
            target_price=current.close - (current.open - current.close) * tp_multiplier,
        )
    return None


class FourHourEngulfingDynamicExitsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 457777 parameters with numeric defaults matching the Pine source."""

    instrument_id: InstrumentId
    bar_type: BarType
    tp_multiplier: PositiveFloat = 1.0
    sl_ticks: PositiveInt = 100
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class FourHourEngulfingDynamicExits(Strategy):
    """Detect two-way engulfing on four-hour closes with fixed-tick stops and dynamic targets.

    Opening brackets are sized only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. The source stop-market (``sl_ticks`` from the
    signal close) and body-sized take-profit stay resting reduce-only bracket legs. An
    opposite signal cancels the bracket, closes reduce-only and opens the new side only in
    ``on_position_closed`` once flat with no pending orders. A live position without a
    resting reduce-only stop (restart, rejected stop leg, external position) is closed
    reduce-only through a persistent exit latch that blocks entries until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exposure snapshot,
    unprotected-position exit latch.
    """

    def __init__(self, config: FourHourEngulfingDynamicExitsConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self.instrument: Instrument | None = None
        self.previous: Candle | None = None
        self._pending_reversal: tuple[TradeSetup, float] | None = None
        self._exit_pending = False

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
        """Seed the prior bar during history; only live closes may place orders."""
        current = Candle(open=bar.open.as_double(), close=bar.close.as_double())
        previous = self.previous
        self.previous = current
        if previous is None or self.instrument is None:
            return
        setup = calculate_trade_setup(
            previous,
            current,
            tp_multiplier=self.config.tp_multiplier,
            sl_ticks=self.config.sl_ticks,
            tick_size=self.instrument.price_increment.as_double(),
        )
        if not allow_orders:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = in_position and not self._has_protective_stop()
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if setup is None:
            return
        same_direction = (setup.direction == "LONG" and is_long) or (
            setup.direction == "SHORT" and is_short
        )
        if same_direction:
            # Pine defaults to pyramiding=0, so same-side signals do not add positions.
            return
        if is_long or is_short:
            # Pine strategy.entry reverses net position; wait for close before opening the other side.
            self._pending_reversal = (setup, current.close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_bracket(setup, current.close)

    def on_position_closed(self, event) -> None:
        """Complete a pending engulfing reversal after this instrument closes."""
        if event.instrument_id != self.config.instrument_id or self._pending_reversal is None:
            return
        setup, signal_close = self._pending_reversal
        self._pending_reversal = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            # Never open the new side while the old side or any order is still live.
            return
        if self.instrument is not None:
            self._submit_bracket(setup, signal_close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_protective_stop(self) -> bool:
        """Return whether a resting reduce-only stop-market protects the open position."""
        for order in self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            if order.is_reduce_only and order.order_type == OrderType.STOP_MARKET:
                return True
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        """Return whether an entry or cancellation workflow remains active."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _position_quantity(self, price: float):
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

    def _submit_bracket(self, setup: TradeSetup, price: float) -> None:
        """Submit a market entry with mutually exclusive limit target and stop-market orders."""
        assert self.instrument is not None
        quantity = self._position_quantity(price)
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.previous = None
        self._pending_reversal = None
        self._exit_pending = False
