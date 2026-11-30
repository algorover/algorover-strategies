from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-average-price-tracking"


class DynamicAveragePriceTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    target_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 10.0
    average_down_pct: PositiveFloat = 50.0
    sma_period: PositiveInt = 20
    max_average_down_entries: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 25.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.61


class DynamicAveragePriceTracking(Strategy):
    """Buy an upward SMA crossover, average down, and exit above average cost.

    The executable FMZ inputs define a 20-bar SMA, a 10 percent loss trigger,
    a 50 percent add-on size, and a 10 percent take-profit. The accompanying
    source description supplies the representable 10 percent initial allocation
    and four-addition cap. Add-on quantities retain the source
    ``floor(current_position * percentage)`` rule.

    Every opening order (initial entry and each add) goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot, so filled gross and
    reserved opening orders count against the current-equity cap. The initial entry
    uses ``order_fraction``; an add expresses the source add quantity as a bounded
    ``strategy_size_multiplier`` of that budget (at most
    ``average_down_pct/100 * (1 + average_down_pct/100) ** (n - 1)`` for add ``n``).
    The add counter advances only when an add order is actually submitted. The added
    ``stop_loss_pct`` loss exit (not in the source; must exceed ``target_loss_pct``)
    closes reduce-only when a completed bar low breaches the percentage below the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing for entry and adds,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicAveragePriceTrackingConfig) -> None:
        super().__init__(config)
        if config.average_down_pct > 100.0:
            raise ValueError("average_down_pct must be <= 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        growth = (1.0 + float(config.average_down_pct) / 100.0) ** int(config.max_average_down_entries)
        if float(config.order_fraction) * growth > float(config.max_total_exposure_fraction):
            raise ValueError(
                "order_fraction * (1 + average_down_pct/100) ** max_average_down_entries "
                "exceeds exposure envelope",
            )
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_pct <= config.target_loss_pct:
            raise ValueError("stop_loss_pct must exceed target_loss_pct")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.sma_period) + 1)
        self._average_down_entries = 0
        self._had_long_position = False
        self._exit_pending = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        crossed_above = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._had_long_position and not is_long:
            self._average_down_entries = 0
        self._had_long_position = is_long

        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(is_long):
                return
            is_long = False

        if self._has_pending():
            return

        if is_long:
            avg_entry, position_qty = self._position_snapshot()
            if avg_entry is None or position_qty is None:
                return
            if bar.high.as_double() >= self.take_profit_level(
                avg_entry,
                float(self.config.take_profit_pct),
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            loss_pct = (bar.close.as_double() - avg_entry) / avg_entry * 100.0
            if (
                loss_pct <= -float(self.config.target_loss_pct)
                and self._average_down_entries < int(self.config.max_average_down_entries)
            ):
                quantity = self.average_down_quantity(
                    position_qty,
                    float(self.config.average_down_pct),
                )
                if quantity > 0 and self._submit_add(float(quantity), bar.close.as_double()):
                    self._average_down_entries += 1
            return

        if crossed_above:
            quantity = self._qty(bar.close.as_double())
            if quantity is not None:
                self._submit_buy(quantity)

    def _advance(self, bar: Bar) -> bool:
        """Update close history and return the completed-bar crossover signal."""
        return self.sma_crossover_signal(
            self._closes,
            bar.close.as_double(),
            int(self.config.sma_period),
        )

    @staticmethod
    def sma_crossover_signal(closes: deque[float], close: float, period: int) -> bool:
        """Append one close and return whether close crossed above its SMA."""
        closes.append(close)
        if len(closes) < period + 1:
            return False
        values = list(closes)
        previous_sma = sum(values[-period - 1 : -1]) / period
        current_sma = sum(values[-period:]) / period
        return values[-2] <= previous_sma and values[-1] > current_sma

    @staticmethod
    def average_down_quantity(position_qty: float, average_down_pct: float) -> int:
        """Return the FMZ add-on quantity after applying its floor operation."""
        return floor(position_qty * average_down_pct / 100.0)

    @staticmethod
    def take_profit_level(avg_entry: float, take_profit_pct: float) -> float:
        """Return the limit-equivalent take-profit price above average entry."""
        return avg_entry * (1.0 + take_profit_pct / 100.0)

    def add_multiplier_bound(self, add_number: int) -> float:
        """Return the static budget multiplier bound for add ``add_number`` (1-based)."""
        pct = float(self.config.average_down_pct) / 100.0
        return pct * (1.0 + pct) ** (add_number - 1)

    def _position_snapshot(self) -> tuple[float | None, float | None]:
        """Return ``(average_open_price, open_quantity)`` for the net position."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None, None
        position = positions[0]
        return float(position.avg_px_open), position.quantity.as_double()

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _submit_add(self, add_quantity: float, price: float) -> bool:
        """Size one average-down add through the managed decision; True when submitted."""
        assert self.instrument is not None
        c = self.config
        budget = float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)
        multiplier = add_quantity * price * float(self.instrument.multiplier) / budget
        multiplier = min(multiplier, self.add_multiplier_bound(self._average_down_entries + 1))
        quantity = self._qty(price, strategy_size_multiplier=multiplier)
        if quantity is None:
            return False
        self._submit_buy(quantity)
        return True

    def _submit_buy(self, quantity) -> None:
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._average_down_entries = 0
        self._had_long_position = False
        self._exit_pending = False
