from __future__ import annotations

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


def marubozu_direction(
    open_price: float,
    high: float,
    low: float,
    close: float,
    bullish_threshold: float,
    bearish_threshold: float,
) -> str | None:
    """Return LONG or SHORT when the completed bar matches the source formula."""
    if high < low or not low <= open_price <= high or not low <= close <= high:
        raise ValueError("bar prices must remain within the high-low range")
    if bullish_threshold <= 0 or bearish_threshold <= 0:
        raise ValueError("thresholds must be positive")
    candle_range = high - low
    if candle_range == 0:
        return None
    body_size = abs(close - open_price) / candle_range * 30.0
    if close > open_price and body_size >= bullish_threshold:
        return "LONG"
    if open_price > close and body_size >= bearish_threshold:
        return "SHORT"
    return None


def bracket_exit_reason(
    side: str,
    bar_open: float,
    high: float,
    low: float,
    reference_price: float,
    target_distance: float,
    stop_distance: float,
) -> str | None:
    """Return the first source bracket level touched by a completed bar."""
    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT")
    if target_distance <= 0 or stop_distance <= 0:
        raise ValueError("exit distances must be positive")
    if high < low or not low <= bar_open <= high:
        raise ValueError("bar prices must satisfy low <= open <= high")

    # The Pine source swaps its named target and stop inputs for short exits.
    if side == "LONG":
        stop = reference_price - stop_distance
        take_profit = reference_price + target_distance
    else:
        stop = reference_price + target_distance
        take_profit = reference_price - stop_distance
    stop_touched = low <= stop if side == "LONG" else high >= stop
    take_touched = high >= take_profit if side == "LONG" else low <= take_profit
    if stop_touched and take_touched:
        high_first = abs(bar_open - high) < abs(bar_open - low)
        if side == "LONG":
            return "TAKE_PROFIT" if high_first else "STOP_LOSS"
        return "STOP_LOSS" if high_first else "TAKE_PROFIT"
    if stop_touched:
        return "STOP_LOSS"
    if take_touched:
        return "TAKE_PROFIT"
    return None


STRATEGY_SLUG = "dynamic-candlestick-big-yang-line"


class DynamicCandlestickBigYangLineConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 434466 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 20
    bullish_threshold: PositiveFloat = 26.0
    bearish_threshold: PositiveFloat = 30.0
    target_points: PositiveFloat = 37.0
    stop_loss_points: PositiveFloat = 24.0
    warmup_days: int = 0
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0023


class DynamicCandlestickBigYangLineStrategy(Strategy):
    """Trade source-direction marubozu bars with tick-sized bracket exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposing signal closes the open position reduce-only
    first and opens the new side only in ``on_position_closed`` once the account is flat
    with no pending orders (the former single doubled netting order is removed). The
    source bracket stop/target exits latch (cancel open orders, keep closing reduce-only)
    until flat with nothing pending. Without a signal reference price the bracket uses
    the actual average entry price; a net position without a strategy position record
    is closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed quantity mapped to
    order_fraction), close-then-open reversal and exit latch.
    """

    def __init__(self, config: DynamicCandlestickBigYangLineConfig) -> None:
        super().__init__(config)
        if config.warmup_days < 0:
            raise ValueError("warmup_days must not be negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self.instrument: Instrument | None = None
        self._entry_reference_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        if self.config.warmup_days > 0:
            self.request_bars(
                self.config.bar_type,
                start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
            )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        assert self.instrument is not None
        bar_open = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        direction = marubozu_direction(
            bar_open,
            high,
            low,
            close,
            float(self.config.bullish_threshold),
            float(self.config.bearish_threshold),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position_side = self._position_side()
        exit_triggered = False
        if position_side is not None:
            reference = self._reference_price()
            tick_size = self.instrument.price_increment.as_double()
            exit_triggered = reference is None or bracket_exit_reason(
                position_side,
                bar_open,
                high,
                low,
                reference,
                tick_size * float(self.config.target_points),
                tick_size * float(self.config.stop_loss_points),
            ) is not None
        if self._exit_pending or exit_triggered:
            self._entry_reference_price = None
            if self._latch_exit(position_side is not None):
                return
            # The latch finished on this bar: the account is flat with nothing pending.
            position_side = None
        if direction is None or direction == position_side or self._has_pending():
            return
        if position_side is not None:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(direction, close)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        self._entry_reference_price = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(direction, price)

    def _reference_price(self) -> float | None:
        if self._entry_reference_price is not None:
            return self._entry_reference_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        avg = float(positions[0].avg_px_open)
        return avg if avg > 0.0 else None

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, direction: str, price: float) -> bool:
        """Submit one managed-size market entry and record the signal reference price."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self._entry_reference_price = price
        self.submit_order(order)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._entry_reference_price = None
        self._exit_pending = False
        self._deferred_entry = None
