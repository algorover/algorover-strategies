from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fixed-fraction-trading-strategy"


def _rebalance_delta(
    *,
    position: float,
    close: float,
    target_notional: float,
    contract_multiplier: float = 1.0,
) -> float | None:
    """Return the signed contract adjustment toward the fixed target notional.

    The source minimum adjustment threshold (strictly more than one contract) is kept.
    """
    if close <= 0.0 or target_notional <= 0.0 or contract_multiplier <= 0.0:
        return None
    target_position = target_notional / (close * contract_multiplier)
    delta = target_position - position
    return delta if abs(delta) > 1.0 else None


class FixedFractionTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class FixedFractionTradingStrategy(Strategy):
    """Maintain the FMZ strategy's fixed long allocation on hourly closes.

    FMZ strategy 427612 submits a close-priced order after each completed bar
    whenever the required adjustment exceeds one contract. Market orders are
    used here to represent Pine close processing in the bar-based engine.

    V3 mapping: the allocation target is a fixed notional of
    ``initial_capital x leverage x order_fraction`` (the source ``percent_invested``
    of equity, no longer compounding). Every buy adjustment is exposure-increasing and
    goes through one shared managed sizing decision with the Runtime exposure snapshot,
    using ``strategy_size_multiplier = shortfall / target`` in (0, 1]. Sell adjustments
    are reduce-only and never exceed the actual position. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar low breaches
    the percentage below the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending; rebalancing resumes on a
    later bar.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fixed-notional target,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FixedFractionTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        in_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(in_position):
                return
            # The exit bar only completes the latch; rebalancing resumes on a later bar.
            return
        if self._has_pending_order():
            return
        close = bar.close.as_double()
        position = float(self.portfolio.net_position(self.config.instrument_id))
        c = self.config
        target_notional = float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)
        multiplier = float(self.instrument.multiplier)
        delta = _rebalance_delta(
            position=position,
            close=close,
            target_notional=target_notional,
            contract_multiplier=multiplier,
        )
        if delta is None:
            return
        if delta > 0.0:
            shortfall = delta * close * multiplier
            quantity = self._qty(
                close, strategy_size_multiplier=min(1.0, shortfall / target_notional),
            )
            if quantity is None:
                return
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )
            return
        excess = min(abs(delta), max(position, 0.0))
        if excess <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(excess, round_down=True)
        except ValueError:
            return
        if float(quantity) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_long:
            # A net position without a strategy long record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_order():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                     "strategy_size_multiplier": strategy_size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending_order(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
