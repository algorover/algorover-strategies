from __future__ import annotations

from datetime import timedelta
from enum import Enum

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema23-ema50-crossover"


class PositionState(Enum):
    """Represent the net position state used by the signal decision."""

    FLAT = "flat"
    LONG = "long"
    SHORT = "short"


class SignalAction(Enum):
    """Represent the single order action selected for a completed bar."""

    BUY = "buy"
    SELL = "sell"
    CLOSE = "close"


def select_signal_action(
    *,
    position: PositionState,
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
    high: float,
    low: float,
    close: float,
    entry_price: float | None,
    long_take_profit_multiplier: float,
    short_take_profit_multiplier: float,
) -> SignalAction | None:
    """Return the source-equivalent action for one completed bar."""
    buy_cross = current_fast > current_slow and previous_fast <= previous_slow
    sell_cross = current_fast < current_slow and previous_fast >= previous_slow
    long_stop = low < current_slow and close < previous_slow
    short_stop = high > current_slow and close > previous_slow
    long_reentry = high > current_slow and close > current_slow and current_fast > current_slow
    short_reentry = low < current_slow and close < current_slow and current_fast < current_slow

    if position == PositionState.LONG:
        if sell_cross or short_reentry:
            return SignalAction.SELL
        if long_stop or (
            entry_price is not None and close >= entry_price * long_take_profit_multiplier
        ):
            return SignalAction.CLOSE
        return None

    if position == PositionState.SHORT:
        if buy_cross or long_reentry:
            return SignalAction.BUY
        if short_stop or (
            entry_price is not None and close <= entry_price * short_take_profit_multiplier
        ):
            return SignalAction.CLOSE
        return None

    if buy_cross or long_reentry:
        return SignalAction.BUY
    if sell_cross or short_reentry:
        return SignalAction.SELL
    return None


class Ema23Ema50CrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the FMZ EMA 23/50 crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 23
    slow_ema_period: PositiveInt = 50
    long_take_profit_multiplier: PositiveFloat = 1.60
    short_take_profit_multiplier: PositiveFloat = 0.75
    warmup_days: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0008


class Ema23Ema50Crossover(Strategy):
    """Trade EMA crossovers, EMA stops, and same-trend reentries.

    Managed runtime contract (V3): one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot (the
    legacy fixed 1-unit order maps to ``order_fraction`` at the benchmark median
    price). A reversal closes reduce-only first and opens the new side only once
    flat with no working orders. The source EMA stop / take-profit close cancels
    orders and latches reduce-only closes until actually flat with no pending
    orders; the take-profit threshold is measured from the actual average fill. A
    migration-added fill-based backstop (``stop_loss_pct``) from the actual average
    fill, checked on completed bars, uses the same latch.
    """

    def __init__(self, config: Ema23Ema50CrossoverConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        config = self.config
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.long_take_profit_multiplier <= 1.0:
            raise ValueError("long_take_profit_multiplier must be greater than 1")
        if config.short_take_profit_multiplier >= 1.0:
            raise ValueError("short_take_profit_multiplier must be less than 1")
        required = config.bar_type.spec.timedelta * config.slow_ema_period
        if timedelta(days=config.warmup_days) < required:
            raise ValueError("warmup_days does not cover the slow EMA initialization")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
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

        indicators_ready = self.fast_ema.initialized and self.slow_ema.initialized
        previous_fast = self.fast_ema.value
        previous_slow = self.slow_ema.value
        self._update_indicators(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._latch_exit()
            return
        if not indicators_ready or self._has_pending():
            return

        position = self._position_state()
        close = bar.close.as_double()
        action = select_signal_action(
            position=position,
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            current_fast=self.fast_ema.value,
            current_slow=self.slow_ema.value,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            entry_price=self._average_entry(),
            long_take_profit_multiplier=self.config.long_take_profit_multiplier,
            short_take_profit_multiplier=self.config.short_take_profit_multiplier,
        )
        if action == SignalAction.CLOSE:
            self._latch_exit()
        elif action in (SignalAction.BUY, SignalAction.SELL):
            side = OrderSide.BUY if action == SignalAction.BUY else OrderSide.SELL
            if position == PositionState.FLAT:
                self._enter(side, close)
            else:
                self._reverse(side, close)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _position_state(self) -> PositionState:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return PositionState.LONG
        if self.portfolio.is_net_short(self.config.instrument_id):
            return PositionState.SHORT
        return PositionState.FLAT

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ) or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._exit_pending = False
        self._pending_reversal = None
