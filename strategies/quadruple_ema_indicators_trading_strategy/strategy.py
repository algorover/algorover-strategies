from __future__ import annotations

from datetime import timedelta
from enum import Enum

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quadruple-ema-indicators-trading-strategy"


class SignalDirection(Enum):
    """Represent the side of a completed-bar crossover order."""

    BUY = "buy"
    SELL = "sell"


def crossover_direction(
    previous_slow: float,
    previous_fast: float,
    slow: float,
    fast: float,
) -> SignalDirection | None:
    """Return the Pine crossover direction using its exact inequalities."""
    if slow > fast and previous_slow <= previous_fast:
        return SignalDirection.BUY
    if slow < fast and previous_slow >= previous_fast:
        return SignalDirection.SELL
    return None


class QuadrupleEmaIndicatorsTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the quadruple-EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_slow_period: PositiveInt = 44
    ema_fast_period: PositiveInt = 72
    dema_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 12
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class QuadrupleEmaIndicatorsTradingStrategy(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 426483.

    Each outer-EMA crossover submits one order in the signal direction: it closes an
    opposite position, or opens one position when flat (the crossovers alternate, so
    the source never adds to a same-side position).

    Strategy Refactor V3: the source fixed 1 BTC order is mapped to a managed
    ``order_fraction`` sized by the shared capital-fraction decision with the Runtime
    exposure snapshot; closes use the actual position reduce-only. A same-side
    signal while a position is open does not add. The source has no loss exit, so
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the
    actual average entry (also after a restart); a net position without a strategy
    position record is closed. The stop exit latches until flat with nothing pending.
    """

    def __init__(self, config: QuadrupleEmaIndicatorsTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.close_ema = ExponentialMovingAverage(config.dema_period)
        self.close_ema_of_ema = ExponentialMovingAverage(config.dema_period)
        self.shifted_ema = ExponentialMovingAverage(config.dema_period)
        self.shifted_ema_of_ema = ExponentialMovingAverage(config.dema_period)
        self.slow_ema = ExponentialMovingAverage(config.ema_slow_period)
        self.fast_ema = ExponentialMovingAverage(config.ema_fast_period)
        self.previous_close: float | None = None
        self.previous_slow: float | None = None
        self.previous_fast: float | None = None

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        direction = self._update_indicators(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction is None or self._has_pending():
            return

        if direction is SignalDirection.BUY:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long:
                self._enter(OrderSide.BUY, bar.close.as_double())
        elif is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_short:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_indicators(self, close: float) -> SignalDirection | None:
        """Update the two DEMA series and return an outer-EMA crossover."""
        self.close_ema.update_raw(close)
        if self.close_ema.initialized:
            self.close_ema_of_ema.update_raw(self.close_ema.value)

        prior_close = self.previous_close
        self.previous_close = close
        if prior_close is None:
            return None

        self.shifted_ema.update_raw(prior_close)
        if self.shifted_ema.initialized:
            self.shifted_ema_of_ema.update_raw(self.shifted_ema.value)
        inner_indicators = (
            self.close_ema,
            self.close_ema_of_ema,
            self.shifted_ema,
            self.shifted_ema_of_ema,
        )
        if not all(indicator.initialized for indicator in inner_indicators):
            return None

        close_dema = 2.0 * self.close_ema.value - self.close_ema_of_ema.value
        shifted_dema = 2.0 * self.shifted_ema.value - self.shifted_ema_of_ema.value
        difference = close_dema - shifted_dema
        self.slow_ema.update_raw(difference)
        self.fast_ema.update_raw(difference)
        if not self.slow_ema.initialized or not self.fast_ema.initialized:
            return None

        slow = self.slow_ema.value
        fast = self.fast_ema.value
        previous_slow = self.previous_slow
        previous_fast = self.previous_fast
        self.previous_slow = slow
        self.previous_fast = fast
        if previous_slow is None or previous_fast is None:
            return None
        return crossover_direction(previous_slow, previous_fast, slow, fast)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.close_ema.reset()
        self.close_ema_of_ema.reset()
        self.shifted_ema.reset()
        self.shifted_ema_of_ema.reset()
        self.slow_ema.reset()
        self.fast_ema.reset()
        self.previous_close = None
        self.previous_slow = None
        self.previous_fast = None
        self._exit_pending = False
