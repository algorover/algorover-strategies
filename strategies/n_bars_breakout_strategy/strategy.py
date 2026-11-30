from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "n-bars-breakout-strategy"


@dataclass(frozen=True)
class BreakoutDecision:
    """A confirmed crossover decision and its prior-window boundary."""

    action: str
    boundary: float


class NBarsBreakoutSignal:
    """Evaluate PineScript-style crossovers against the prior N source bars."""

    def __init__(self, n_bars: int, source: str) -> None:
        if n_bars < 1:
            raise ValueError("n_bars must be at least 1")
        if source not in {"Close", "High/Low"}:
            raise ValueError("source must be 'Close' or 'High/Low'")
        self.n_bars = n_bars
        self.source = source
        self.bull_history: deque[float] = deque(maxlen=n_bars)
        self.bear_history: deque[float] = deque(maxlen=n_bars)
        self.previous_bull: float | None = None
        self.previous_bear: float | None = None
        self.previous_highest: float | None = None
        self.previous_lowest: float | None = None

    def update(self, high: float, low: float, close: float) -> BreakoutDecision | None:
        """Return an entry or exit only when the current bar completes a cross."""
        bull = close if self.source == "Close" else high
        bear = close if self.source == "Close" else low
        highest = max(self.bull_history) if len(self.bull_history) == self.n_bars else None
        lowest = min(self.bear_history) if len(self.bear_history) == self.n_bars else None

        decision: BreakoutDecision | None = None
        if (
            highest is not None
            and self.previous_highest is not None
            and self.previous_bull is not None
            and bull > highest
            and self.previous_bull <= self.previous_highest
        ):
            decision = BreakoutDecision("ENTER_LONG", highest)
        elif (
            lowest is not None
            and self.previous_lowest is not None
            and self.previous_bear is not None
            and bear < lowest
            and self.previous_bear >= self.previous_lowest
        ):
            decision = BreakoutDecision("EXIT_LONG", lowest)

        self.bull_history.append(bull)
        self.bear_history.append(bear)
        self.previous_bull = bull
        self.previous_bear = bear
        self.previous_highest = highest
        self.previous_lowest = lowest
        return decision


class NBarsBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 448067."""

    instrument_id: InstrumentId
    bar_type: BarType
    n_bars: PositiveInt = 5
    source: str = "Close"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 22
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.025
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.03


class NBarsBreakoutStrategy(Strategy):
    """Long-only N-bar breakout strategy migrated from PineScript.

    Managed runtime (Strategy Refactor V3): the resting limit entry at the signal
    bar open is sized by ``capital_fraction_decision`` against the Runtime exposure
    snapshot, which counts the open position and resting opening orders. The legacy
    25%-of-equity allocation maps to ``leverage`` 10 x ``order_fraction`` 0.025. The
    source has no loss exit, so an added ``stop_loss_pct`` stop from the actual
    average fill cancels open orders (including resting entries) and latches
    reduce-only closing until flat (no entry on that path).
    """

    def __init__(self, config: NBarsBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal = NBarsBreakoutSignal(config.n_bars, config.source)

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
            self._update_signal(data, submit=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._update_signal(bar, submit=True)

    def _update_signal(self, bar: Bar, submit: bool) -> None:
        decision = self.signal.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not submit:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            self._latch_exit(not self.portfolio.is_flat(self.config.instrument_id))
            return
        if decision is None:
            return
        if decision.action == "ENTER_LONG":
            if not is_long:
                self._submit_long_limit(bar.open.as_double())
        elif is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _submit_long_limit(self, limit_price: float) -> None:
        """Submit the FMZ limit entry at the signal bar open with managed sizing."""
        assert self.instrument is not None
        if limit_price <= 0:
            return
        quantity = self._qty(limit_price)
        if quantity is None:
            return
        price = self.instrument.make_price(limit_price)
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=price,
        )
        self.submit_order(order)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
