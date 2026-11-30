from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "engulfing-breakout-confirmation"


@dataclass(frozen=True)
class Candle:
    """Price structure of a closed bar."""

    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class TradeSetup:
    """Signal direction with the source strategy's stop-loss and take-profit prices."""

    direction: str
    stop_price: float
    target_price: float


def is_bullish_engulfing(previous: Candle, current: Candle) -> bool:
    """Detect bullish engulfing with the four strict Pine inequalities."""
    return (
        previous.close < previous.open
        and current.close > current.open
        and current.open < previous.close
        and current.close > previous.open
    )


def is_bearish_engulfing(previous: Candle, current: Candle) -> bool:
    """Detect bearish engulfing with the four strict Pine inequalities."""
    return (
        previous.close > previous.open
        and current.close < current.open
        and current.open > previous.close
        and current.close < previous.open
    )


class EngulfingSignalState:
    """Keep recent engulfing levels and preserve the source's append-before-confirm order."""

    def __init__(self, history_size: int = 10, confirmation_count: int = 2) -> None:
        if confirmation_count > history_size:
            raise ValueError("confirmation count cannot exceed engulfing level history")
        self.bull_highs: deque[float] = deque(maxlen=history_size)
        self.bear_lows: deque[float] = deque(maxlen=history_size)
        self.confirmation_count = confirmation_count

    def evaluate(
        self,
        previous: Candle,
        current: Candle,
        *,
        pip_offset: float,
    ) -> TradeSetup | None:
        """Update engulfing levels and return the trade zone created by this bar."""
        bullish = is_bullish_engulfing(previous, current)
        bearish = is_bearish_engulfing(previous, current)
        if bullish:
            self.bull_highs.appendleft(current.high)
        if bearish:
            self.bear_lows.appendleft(current.low)

        if bullish:
            broken = sum(current.high > level for level in self.bear_lows)
            if broken >= self.confirmation_count:
                return TradeSetup(
                    direction="LONG",
                    stop_price=current.low - pip_offset,
                    target_price=current.high + pip_offset,
                )
        if bearish:
            broken = sum(current.low < level for level in self.bull_highs)
            if broken >= self.confirmation_count:
                return TradeSetup(
                    direction="SHORT",
                    stop_price=current.high + pip_offset,
                    target_price=current.low - pip_offset,
                )
        return None

    def reset(self) -> None:
        """Clear engulfing levels from a reusable instance."""
        self.bull_highs.clear()
        self.bear_lows.clear()


class EngulfingBreakoutConfirmationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 490798 parameters with defaults preserved from the Pine source.

    The legacy 10% equity ``notional_fraction`` is replaced by managed sizing:
    ``initial_capital * leverage * order_fraction`` is the target opening
    notional, capped by Runtime current equity.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    pip_size: PositiveFloat = 0.0001
    pip_offset_multiplier: PositiveFloat = 30.0
    history_size: PositiveInt = 10
    confirmation_count: PositiveInt = 2
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class EngulfingBreakoutConfirmation(Strategy):
    """Faithful FMZ 490798 migration of the 15-minute two-way engulfing confirmation strategy.

    Managed runtime contract: one netting position whose market entry is sized
    by the shared capital-fraction decision against the Runtime exposure
    snapshot; the venue bracket's reduce-only stop-market child is the loss
    exit. An open position without a working reduce-only stop (e.g. after a
    restart or a rejected child) cannot rebuild the bar-derived zone, so it
    cancels orders and latches reduce-only closes until actually flat with no
    working orders; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and unprotected
    position exit latch.
    """

    def __init__(self, config: EngulfingBreakoutConfirmationConfig) -> None:
        super().__init__(config)
        if config.confirmation_count > config.history_size:
            raise ValueError("confirmation_count cannot exceed history_size")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_state = EngulfingSignalState(
            history_size=config.history_size,
            confirmation_count=config.confirmation_count,
        )
        self.previous: Candle | None = None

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
        """Update patterns in close order; historical warm-up only accumulates state."""
        current = Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        previous = self.previous
        self.previous = current
        setup = None
        if previous is not None:
            setup = self.signal_state.evaluate(
                previous,
                current,
                pip_offset=self.config.pip_size * self.config.pip_offset_multiplier,
            )
        if not allow_orders:
            return
        if self._exit_pending or self._unprotected():
            self._exit_pending = True
            self._run_exit_latch()
            return
        if setup is None or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (setup.direction == "LONG" and is_long) or (setup.direction == "SHORT" and is_short):
            return
        if is_long or is_short:
            # Pine strategy.entry reverses the net position; close first to avoid competing async orders.
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_bracket(setup, current.close)

    def _has_pending_orders(self) -> bool:
        """Return whether the strategy has open or in-flight orders."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _position_quantity(self, price: float):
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

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _unprotected(self) -> bool:
        """Return whether an open position lacks a working reduce-only stop order."""
        if not self._open_positions():
            return False
        return not any(
            getattr(order, "is_reduce_only", False)
            and getattr(order, "order_type", None) == OrderType.STOP_MARKET
            for order in self._open_orders()
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def _submit_bracket(self, setup: TradeSetup, price: float) -> None:
        """Submit a market entry with OCO exits bound to the engulfing zone."""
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
        self.previous = None
        self._exit_pending = False
