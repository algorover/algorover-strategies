from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class PositionSnapshot:
    """Return structure for the active net position used by ROI management."""

    is_long: bool
    entry_price: float
    quantity: float


@dataclass(frozen=True)
class RoiAction:
    """Return structure for a staged stop, partial exit, or full exit decision."""

    stop_price: float | None
    partial_exit: bool
    full_exit: bool


def update_trailing_stop(
    *,
    source: float,
    previous_source: float | None,
    previous_stop: float | None,
    loss: float,
) -> float:
    """Return the next recursive ATR stop using the Pine branch order."""
    if previous_stop is None or previous_source is None:
        return source - loss
    if source > previous_stop and previous_source > previous_stop:
        return max(previous_stop, source - loss)
    if source < previous_stop and previous_source < previous_stop:
        return min(previous_stop, source + loss)
    return source - loss if source > previous_stop else source + loss


def crossover_signal(
    *,
    source: float,
    previous_source: float | None,
    stop: float,
    previous_stop: float | None,
    ema: float,
) -> tuple[bool, bool]:
    """Return ``(buy, sell)`` after applying the EMA trend filter."""
    if previous_source is None or previous_stop is None:
        return False, False
    buy = previous_source <= previous_stop and source > stop and source > ema
    sell = previous_source >= previous_stop and source < stop and source < ema
    return buy, sell


def roi_action(
    *,
    is_long: bool,
    entry_price: float,
    close: float,
    roi_close: float,
    partial_taken: bool,
) -> RoiAction:
    """Return the source ROI tier action for the current bar close."""
    profit = (
        (close - entry_price) / entry_price * 100.0
        if is_long
        else (entry_price - close) / entry_price * 100.0
    )
    if profit >= roi_close:
        return RoiAction(stop_price=None, partial_exit=False, full_exit=True)
    if profit >= 80.0:
        multiplier = 1.60 if is_long else 0.40
        return RoiAction(entry_price * multiplier, False, False)
    if profit >= 50.0:
        multiplier = 1.30 if is_long else 0.70
        return RoiAction(entry_price * multiplier, not partial_taken, False)
    if profit >= 20.0:
        return RoiAction(entry_price, False, False)
    return RoiAction(stop_price=None, partial_exit=False, full_exit=False)


class AtrDynamicTrailingStopTrendFollowingConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for FMZ strategy 482822."""

    instrument_id: InstrumentId
    bar_type: BarType
    sensitivity: PositiveFloat = 1.1
    atr_period: PositiveInt = 200
    ema_period: PositiveInt = 50
    roi_close: PositiveFloat = 100.0
    warmup_days: PositiveInt = 220


class AtrDynamicTrailingStopTrendFollowing(Strategy):
    """Trade ATR stop crossovers with EMA filtering and staged ROI exits."""

    def __init__(self, config: AtrDynamicTrailingStopTrendFollowingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period)
        self._previous_source: float | None = None
        self._trailing_stop: float | None = None
        self._ema: float | None = None
        self._partial_taken = False
        self._active_stop_price: float | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy, sell = self._update_signal(bar)
        snapshot = self._position_snapshot()
        if snapshot is None:
            self._reset_position_management()
            if self._has_pending_orders():
                return
            if buy:
                self._enter(OrderSide.BUY, bar.close.as_double())
            elif sell:
                self._enter(OrderSide.SELL, bar.close.as_double())
            return

        if (snapshot.is_long and sell) or (not snapshot.is_long and buy):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL if snapshot.is_long else OrderSide.BUY, bar.close.as_double())
            self._reset_position_management()
            return

        action = roi_action(
            is_long=snapshot.is_long,
            entry_price=snapshot.entry_price,
            close=bar.close.as_double(),
            roi_close=float(self.config.roi_close),
            partial_taken=self._partial_taken,
        )
        if action.full_exit:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action.stop_price is not None and action.stop_price != self._active_stop_price:
            self._replace_protective_stop(snapshot, action.stop_price)
        if action.partial_exit:
            self._submit_partial_exit(snapshot)
            self._partial_taken = True

    def _update_signal(self, bar: Bar) -> tuple[bool, bool]:
        """Update ATR, EMA, and stop state, then return ``(buy, sell)``."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.atr.update_raw(high, low, close)

        alpha = 2.0 / (int(self.config.ema_period) + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema
        if not self.atr.initialized:
            self._previous_source = close
            return False, False

        previous_stop = self._trailing_stop
        stop = update_trailing_stop(
            source=close,
            previous_source=self._previous_source,
            previous_stop=previous_stop,
            loss=float(self.config.sensitivity) * self.atr.value,
        )
        signal = crossover_signal(
            source=close,
            previous_source=self._previous_source,
            stop=stop,
            previous_stop=previous_stop,
            ema=self._ema,
        )
        self._previous_source = close
        self._trailing_stop = stop
        return signal

    def _position_snapshot(self) -> PositionSnapshot | None:
        """Return the first open net position as a normalized snapshot."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        position = positions[0]
        return PositionSnapshot(
            is_long=position.is_long,
            entry_price=float(position.avg_px_open),
            quantity=position.quantity.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except (OrderSizingError, ValueError) as exc:
            if isinstance(exc, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug="atr-dynamic-trailing-stop-trend-following", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="atr-dynamic-trailing-stop-trend-following", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double()})
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _submit_partial_exit(self, snapshot: PositionSnapshot) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(snapshot.quantity * 0.5, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if snapshot.is_long else OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
            )
        )

    def _replace_protective_stop(self, snapshot: PositionSnapshot, stop_price: float) -> None:
        assert self.instrument is not None
        self.cancel_all_orders(self.config.instrument_id)
        try:
            trigger_price = self.instrument.make_price(stop_price)
            quantity = self.instrument.make_qty(snapshot.quantity, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if snapshot.is_long else OrderSide.BUY,
                quantity=quantity,
                trigger_price=trigger_price,
                reduce_only=True,
            )
        )
        self._active_stop_price = stop_price

    def _reset_position_management(self) -> None:
        self._partial_taken = False
        self._active_stop_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._previous_source = None
        self._trailing_stop = None
        self._ema = None
        self._reset_position_management()
