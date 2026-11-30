from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def signal_direction(
    previous_short_ema: float,
    previous_long_ema: float,
    short_ema: float,
    long_ema: float,
) -> OrderSide | None:
    """Return the PineScript crossover direction for a completed bar."""
    if previous_short_ema <= previous_long_ema and short_ema > long_ema:
        return OrderSide.BUY
    if previous_short_ema >= previous_long_ema and short_ema < long_ema:
        return OrderSide.SELL
    return None


def protective_prices(
    signal_close: float,
    signal_long_ema: float,
    side: OrderSide,
    take_profit_pips: int,
    stop_loss_pips: int,
    pip_size: float,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices as a ``(tp, sl)`` pair."""
    take_profit_offset = take_profit_pips * pip_size
    stop_loss_offset = stop_loss_pips * pip_size
    if side == OrderSide.BUY:
        return (
            signal_close + take_profit_offset,
            signal_long_ema - stop_loss_offset,
        )
    return (
        signal_close - take_profit_offset,
        signal_long_ema + stop_loss_offset,
    )


STRATEGY_SLUG = "ema-crossover-dual-tp-sl"


class EmaCrossoverDualTpSlStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the four-hour EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 20
    ema_long_length: PositiveInt = 50
    tp_pips: PositiveInt = 200
    sl_pips: PositiveInt = 100
    warmup_days: PositiveInt = 11
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00058886
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000707
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class EmaCrossoverDualTpSlStrategy(Strategy):
    """Faithful bar-based migration of FMZ strategy 458049.

    Opening bracket orders (market entry, reduce-only take-profit limit and stop-market)
    are sized only through the shared managed capital-fraction decision with the Runtime
    exposure snapshot (``order_fraction`` replaces the fixed one-unit quantity). An
    opposite crossover cancels the bracket and closes reduce-only first; the new bracket
    is submitted in ``on_position_closed`` only when flat with nothing pending. A position
    without a live protective stop order (e.g. after a restart or a lost bracket leg), or
    without a strategy position record, is closed through an exit latch that cancels open
    orders and keeps closing reduce-only until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, unprotected-position exit
    latch.
    """

    def __init__(self, config: EmaCrossoverDualTpSlStrategyConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("Short EMA length must be less than long EMA length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.short_ema = ExponentialMovingAverage(config.ema_short_length)
        self.long_ema = ExponentialMovingAverage(config.ema_long_length)
        self._pending_reversal: tuple[OrderSide, float, float, float] | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_short_ema = self.short_ema.value
        previous_long_ema = self.long_ema.value
        self._update_indicators(bar)
        # A deferred reversal belongs to the bar that produced it only.
        self._pending_reversal = None
        in_position = self._has_position()
        if self._exit_pending or (in_position and not self._is_protected()):
            if self._latch_exit(in_position):
                return
            in_position = False
        if not self.short_ema.initialized or not self.long_ema.initialized:
            return

        side = signal_direction(
            previous_short_ema,
            previous_long_ema,
            self.short_ema.value,
            self.long_ema.value,
        )
        if side is None:
            return

        close = bar.close.as_double()
        take_profit, stop_loss = protective_prices(
            close,
            self.long_ema.value,
            side,
            self.config.tp_pips,
            self.config.sl_pips,
            self.instrument.price_increment.as_double(),
        )
        if self._position_is_opposite(side):
            # PineScript strategy.entry reverses an existing opposite position; here the
            # old side is closed reduce-only first and the new side opens once flat.
            self._pending_reversal = (side, take_profit, stop_loss, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not in_position and not self._has_pending_orders():
            self._submit_entry(side, take_profit, stop_loss, close)

    def on_position_closed(self, event) -> None:
        """Submit a queued reversal only once the prior position is flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id:
            return
        pending_reversal = self._pending_reversal
        if pending_reversal is None:
            return
        self._pending_reversal = None
        if self._exit_pending or self._has_position() or self._has_pending_orders():
            return
        self._submit_entry(*pending_reversal)

    def _update_indicators(self, bar: Bar) -> None:
        close_price = bar.close.as_double()
        self.short_ema.update_raw(close_price)
        self.long_ema.update_raw(close_price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _is_protected(self) -> bool:
        """Return True when a strategy position record and a live stop order exist."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        orders = list(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
        ) + list(
            self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id),
        )
        return any(order.order_type == OrderType.STOP_MARKET for order in orders)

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

    def _has_position(self) -> bool:
        return self.portfolio.is_net_long(
            self.config.instrument_id
        ) or self.portfolio.is_net_short(self.config.instrument_id)

    def _position_is_opposite(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_short(self.config.instrument_id)
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _submit_entry(
        self,
        side: OrderSide,
        take_profit: float,
        stop_loss: float,
        price: float,
    ) -> None:
        assert self.instrument is not None
        if take_profit <= 0.0 or stop_loss <= 0.0:
            return
        quantity = self._qty(price)
        if quantity is None:
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_loss),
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.short_ema.reset()
        self.long_ema.reset()
        self._pending_reversal = None
        self._exit_pending = False
