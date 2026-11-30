from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "three-high-candle-reversal"


@dataclass(frozen=True)
class Candle:
    """Minimal closed-bar values used by the source-compatible signal helpers."""

    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class EntrySignal:
    """Return structure for the three prior candles and their source range."""

    enter_long: bool
    current_percent: float | None


def three_high_candle_signal(
    candles: tuple[Candle, ...],
    minimum_percent: float,
    maximum_percent: float,
) -> EntrySignal:
    """Return the Pine entry signal calculated from exactly three prior bars."""
    if len(candles) != 3:
        return EntrySignal(enter_long=False, current_percent=None)
    highest_close = max(candle.close for candle in candles)
    if highest_close == 0.0:
        return EntrySignal(enter_long=False, current_percent=None)
    current_percent = 100.0 - (
        min(candle.open for candle in candles) / highest_close * 100.0
    )
    all_bullish = all(candle.open < candle.close for candle in candles)
    return EntrySignal(
        enter_long=(
            all_bullish
            and current_percent > minimum_percent
            and current_percent < maximum_percent
        ),
        current_percent=current_percent,
    )


def should_exit_long(
    *,
    entry_price: float,
    current_close: float,
    previous_candle: Candle,
    position_quantity: float,
    profit_target_percent: float,
    stop_loss_percent: float,
    profit_reversal_threshold: float,
) -> bool:
    """Return the source close-based stop, target, or profitable red-bar exit."""
    stop_price = entry_price * (100.0 - stop_loss_percent) * 0.01
    target_price = entry_price * (100.0 + profit_target_percent) * 0.01
    open_profit = (current_close - entry_price) * position_quantity
    reduce_risk = (
        previous_candle.close < previous_candle.open
        and open_profit > profit_reversal_threshold
    )
    return current_close <= stop_price or reduce_risk or current_close >= target_price


class ThreeHighCandleReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the representable defaults of FMZ strategy 442082."""

    instrument_id: InstrumentId
    bar_type: BarType
    pattern_min_percent: PositiveFloat = 0.2
    pattern_max_percent: PositiveFloat = 0.5
    declared_target_percent: PositiveFloat = 0.5
    profit_target_percent: PositiveFloat = 1.0
    stop_loss_percent: PositiveFloat = 0.4
    profit_reversal_threshold: PositiveFloat = 0.47
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.045


class ThreeHighCandleReversal(Strategy):
    """Trade the FMZ three-high-candle long reversal on closed hourly bars."""

    def __init__(self, config: ThreeHighCandleReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.previous_candles: deque[Candle] = deque(maxlen=3)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._append_candle(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = three_high_candle_signal(
            tuple(self.previous_candles),
            minimum_percent=float(self.config.pattern_min_percent),
            maximum_percent=float(self.config.pattern_max_percent),
        )
        current = self._append_candle(bar)
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if self._exit_pending and self._latch_exit(bool(positions)):
            return

        if positions:
            position = positions[0]
            owned = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not position.is_long or not owned:
                # Unexpected short or a net position without a strategy record: close it.
                self._latch_exit(True)
                return
            if len(self.previous_candles) >= 2:
                previous = self.previous_candles[-2]
                if should_exit_long(
                    entry_price=float(position.avg_px_open),
                    current_close=current.close,
                    previous_candle=previous,
                    position_quantity=position.quantity.as_double(),
                    profit_target_percent=float(self.config.profit_target_percent),
                    stop_loss_percent=float(self.config.stop_loss_percent),
                    profit_reversal_threshold=float(self.config.profit_reversal_threshold),
                ):
                    self._latch_exit(True)
            return

        if self._has_pending_orders() or not signal.enter_long:
            return
        self._submit_long_entry(current.close)

    def _append_candle(self, bar: Bar) -> Candle:
        candle = Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self.previous_candles.append(candle)
        return candle

    def _submit_long_entry(self, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.previous_candles.clear()
