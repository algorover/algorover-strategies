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


STRATEGY_SLUG = "triple-ema-breakout"


class SignalDirection(Enum):
    """Represent the persistent direction emitted by the source script."""

    LONG = "long"
    SHORT = "short"


def triple_ema_value(ema1: float, ema2: float, ema3: float) -> float:
    """Return the TEMA value from the three nested EMA values."""
    return 3.0 * ema1 - 3.0 * ema2 + ema3


def breakout_direction(
    close: float,
    tema: float,
    previous: SignalDirection | None,
    reverse: bool = False,
) -> SignalDirection | None:
    """Return the source direction, retaining the prior value on equality."""
    direction = previous
    if close > tema:
        direction = SignalDirection.LONG
    elif close < tema:
        direction = SignalDirection.SHORT

    if not reverse or direction is None:
        return direction
    return SignalDirection.SHORT if direction is SignalDirection.LONG else SignalDirection.LONG


class TripleEmaBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ triple-EMA breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    tema_period: PositiveInt = 26
    reverse: bool = False
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.07670952


class TripleEmaBreakout(Strategy):
    """Trade the completed-bar TEMA direction from FMZ strategy 426906.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed 1 BTC
    order maps to order_fraction 0.0639246 of initial_capital 100000 at leverage 10
    (median BTC daily close 63924.6, 2026-05-22..2026-08-20). V3 adds a
    ``stop_loss_pct`` loss exit (not in the source) from the actual average entry
    (``avg_px_open``) on completed bars; it cancels open orders and latches reduce-only
    closes until flat with nothing pending, after which the persistent TEMA direction
    may re-enter. A position without a strategy record is closed. A direction change
    closes first and opens the new side only after ``on_position_closed`` proves the
    account flat with nothing pending (the source closed and opened on the same bar).
    """

    def __init__(self, config: TripleEmaBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.ema1 = ExponentialMovingAverage(config.tema_period)
        self.ema2 = ExponentialMovingAverage(config.tema_period)
        self.ema3 = ExponentialMovingAverage(config.tema_period)
        self.source_direction: SignalDirection | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        direction = self._update_signal(close)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction is None or self._has_pending():
            return
        if direction is SignalDirection.LONG and not is_long:
            self._stage(OrderSide.BUY, close)
        elif direction is SignalDirection.SHORT and not is_short:
            self._stage(OrderSide.SELL, close)

    def _update_signal(self, close: float) -> SignalDirection | None:
        """Update the nested EMA chain and return a signal when fully warm."""
        self.ema1.update_raw(close)
        self.ema2.update_raw(self.ema1.value)
        self.ema3.update_raw(self.ema2.value)
        if not (self.ema1.initialized and self.ema2.initialized and self.ema3.initialized):
            return None

        tema = triple_ema_value(self.ema1.value, self.ema2.value, self.ema3.value)
        self.source_direction = breakout_direction(
            close,
            tema,
            self.source_direction,
        )
        if not self.config.reverse or self.source_direction is None:
            return self.source_direction
        return (
            SignalDirection.SHORT
            if self.source_direction is SignalDirection.LONG
            else SignalDirection.LONG
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema1.reset()
        self.ema2.reset()
        self.ema3.reset()
        self.source_direction = None
        self._exit_pending = False
        self._deferred_entry = None
