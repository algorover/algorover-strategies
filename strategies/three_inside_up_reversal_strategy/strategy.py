from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "three-inside-up-reversal-strategy"


@dataclass(frozen=True)
class Candle:
    """Return structure containing the prices used by the three-bar pattern."""

    open: float
    high: float
    low: float
    close: float


class ThreeInsideUpReversalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Three Inside Up reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_points: PositiveFloat = 20.0
    stop_loss_points: PositiveFloat = 20.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00095


def is_three_inside_up(first: Candle, second: Candle, third: Candle) -> bool:
    """Return whether three completed bars satisfy every FMZ source condition."""

    return (
        first.open > first.close
        and second.close > second.open
        and second.close <= first.open
        and first.close <= second.open
        and second.close - second.open < first.open - first.close
        and third.close > third.open
        and third.close > second.close
        and third.open > second.open
        and third.close > first.open
    )


def exit_reason(
    candle: Candle,
    reference_price: float,
    take_profit_points: float,
    stop_loss_points: float,
) -> str | None:
    """Return the first short exit condition in the FMZ evaluation order."""

    if candle.low <= reference_price - take_profit_points:
        return "take_profit"
    if candle.high >= reference_price + stop_loss_points:
        return "stop_loss"
    return None


class ThreeInsideUpReversalStrategy(Strategy):
    """Short-only three-candle reversal strategy ported from FMZ strategy 430583."""

    def __init__(self, config: ThreeInsideUpReversalStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_points < 0.01 or config.take_profit_points < 0.01:
            raise ValueError("take_profit_points and stop_loss_points must be >= 0.01")
        self.instrument: Instrument | None = None
        self._candles: list[Candle] = []
        self._reference_price: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    @staticmethod
    def _to_candle(bar: Bar) -> Candle:
        """Convert a NautilusTrader bar into the source price structure."""

        return Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _append_candle(self, candle: Candle) -> None:
        """Retain exactly the two completed bars required by the next signal."""

        self._candles.append(candle)
        if len(self._candles) > 2:
            self._candles.pop(0)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_candle(self._to_candle(data))

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        current = self._to_candle(bar)
        signal = len(self._candles) == 2 and is_three_inside_up(
            self._candles[0],
            self._candles[1],
            current,
        )
        self._append_candle(current)

        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if self._exit_pending:
            if not self._latch_exit(in_position):
                self._clear_position_state()
            return

        # The source resets its exit reference to each qualifying signal close.
        if signal:
            self._reference_price = current.close
            if self._can_enter():
                self._enter_short(current.close)

        if not in_position:
            return

        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_short:
            # Net position without a strategy short record: close rather than hold unprotected.
            self._close_position("unrecorded_position")
            return
        entry = float(positions[0].avg_px_open)
        if self._reference_price is None:
            # Restart: rebuild the source reference from the actual average fill.
            self._reference_price = entry
        reason = exit_reason(
            current,
            self._reference_price,
            float(self.config.take_profit_points),
            float(self.config.stop_loss_points),
        )
        if reason is None and current.high >= entry + float(self.config.stop_loss_points):
            # Fill-based backstop: the source reference can move with later signal closes.
            reason = "stop_loss_from_entry"
        if reason is not None:
            self._close_position(reason)

    def _can_enter(self) -> bool:
        return (
            self.portfolio.is_flat(self.config.instrument_id)
            and not self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            and not self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_short(self, price: float) -> None:
        """Submit the short entry sized from the managed capital budget."""

        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def _close_position(self, reason: str) -> None:
        """Close the short after the source profit or loss threshold is touched."""

        self.log.info(f"Closing Three Inside Up short position: {reason}")
        self._latch_exit(True)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _clear_position_state(self) -> None:
        self._reference_price = None
        self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._candles.clear()
        self._clear_position_state()
