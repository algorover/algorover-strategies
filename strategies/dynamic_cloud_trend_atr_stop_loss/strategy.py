"""FMZ Ichimoku crossover strategy with fixed ATR stop orders."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType, TriggerType
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def _midpoint(
    highs: Sequence[float],
    lows: Sequence[float],
    end_index: int,
    period: int,
) -> float:
    """Return the midpoint of the highest high and lowest low in a window."""
    start_index = end_index - period + 1
    return (
        max(highs[start_index : end_index + 1])
        + min(lows[start_index : end_index + 1])
    ) / 2.0


def _wilder_atr(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    period: int,
) -> float | None:
    """Return PineScript-compatible ATR using Wilder's recursive average."""
    if len(closes) < period:
        return None
    true_ranges: list[float] = []
    for index, (high, low) in enumerate(zip(highs, lows, strict=True)):
        if index == 0:
            true_ranges.append(high - low)
        else:
            previous_close = closes[index - 1]
            true_ranges.append(
                max(high - low, abs(high - previous_close), abs(low - previous_close))
            )
    value = sum(true_ranges[:period]) / period
    for true_range in true_ranges[period:]:
        value = ((period - 1) * value + true_range) / period
    return value


def evaluate_source_signals(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    conversion_period: int,
    base_period: int,
    senkou_b_period: int,
    displacement: int,
    atr_period: int,
) -> tuple[str | None, bool, bool, float | None]:
    """Return entry direction, long exit, short exit, and current ATR.

    The tuple preserves the source's completed-bar crossover and its literal
    ``close[displacement]`` comparisons. Cloud spans are not displaced in the
    entry conditions because PineScript plot offsets do not change values.
    """
    required = max(
        conversion_period + 1,
        base_period + 1,
        senkou_b_period,
        displacement + 1,
        atr_period,
    )
    if min(len(highs), len(lows), len(closes)) < required:
        return None, False, False, None

    current = len(closes) - 1
    previous = current - 1
    tenkan = _midpoint(highs, lows, current, conversion_period)
    previous_tenkan = _midpoint(highs, lows, previous, conversion_period)
    kijun = _midpoint(highs, lows, current, base_period)
    previous_kijun = _midpoint(highs, lows, previous, base_period)
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = _midpoint(highs, lows, current, senkou_b_period)
    lagging_close = closes[current - displacement]
    close = closes[current]
    crossed_above = previous_tenkan <= previous_kijun and tenkan > kijun
    crossed_below = previous_tenkan >= previous_kijun and tenkan < kijun

    entry: str | None = None
    if crossed_above and close > senkou_a and close > senkou_b and lagging_close > close:
        entry = "LONG"
    elif crossed_below and close < senkou_a and close < senkou_b and lagging_close < close:
        entry = "SHORT"

    atr = _wilder_atr(highs, lows, closes, atr_period)
    exit_long = crossed_below or lagging_close < close
    exit_short = crossed_above or lagging_close > close
    return entry, exit_long, exit_short, atr


STRATEGY_SLUG = "dynamic-cloud-trend-atr-stop-loss"


class DynamicCloudTrendAtrStopLossStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving every representable FMZ numeric default."""

    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DynamicCloudTrendAtrStopLossStrategy(Strategy):
    """Trade source crossovers and attach a fixed ATR stop after each fill.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot; no account balance is read. A reversal cancels the
    resting stop and closes reduce-only first, then opens only in ``on_position_closed``
    once the account is flat with no pending orders. The source reduce-only ATR
    stop-market order attached after each entry fill is the loss exit.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (notional_fraction of
    account balance replaced by order_fraction of initial_capital x leverage) and
    flat/no-pending reversal guard. 2026-09-26: restart protection - every live bar, a
    net position without an open (or in-flight) reduce-only stop gets the stop
    re-submitted at the cached ``avg_px_open`` -/+ atr_multiplier x current ATR; without
    ATR, a single strategy position record, or when that stop is already crossed, the
    position is closed through a reduce-only exit latch that blocks entries until flat
    with nothing pending.
    """

    def __init__(self, config: DynamicCloudTrendAtrStopLossStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque()
        self._pending_side: OrderSide | None = None
        self._pending_stop_price: float | None = None
        self._entry_order_id: ClientOrderId | None = None
        self._entry_quantity: Quantity | None = None
        self._last_price: float | None = None
        self._last_atr: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        self._last_price = bar.close.as_double()
        entry, exit_long, exit_short, atr = evaluate_source_signals(
            highs=[item.high.as_double() for item in self._bars],
            lows=[item.low.as_double() for item in self._bars],
            closes=[item.close.as_double() for item in self._bars],
            conversion_period=self.config.conversion_period,
            base_period=self.config.base_period,
            senkou_b_period=self.config.senkou_b_period,
            displacement=self.config.displacement,
            atr_period=self.config.atr_period,
        )
        self._last_atr = atr
        if self._restart_guard(self._last_price):
            return

        if entry == "LONG":
            self._handle_entry(OrderSide.BUY)
            return
        elif entry == "SHORT":
            self._handle_entry(OrderSide.SELL)
            return

        if self.portfolio.is_net_long(self.config.instrument_id) and exit_long:
            self._close_position()
        elif self.portfolio.is_net_short(self.config.instrument_id) and exit_short:
            self._close_position()

    def _close_position(self) -> None:
        """Cancel the protective stop before submitting a reduce-only close."""
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _handle_entry(self, side: OrderSide) -> None:
        if self._last_price is None or self._last_atr is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        same_side = is_long if side == OrderSide.BUY else is_short
        opposite_side = is_short if side == OrderSide.BUY else is_long
        stop_price = self._last_price + (
            -self.config.atr_multiplier * self._last_atr
            if side == OrderSide.BUY
            else self.config.atr_multiplier * self._last_atr
        )
        if opposite_side:
            self._pending_side = side
            self._pending_stop_price = stop_price
            self._close_position()
        elif not same_side:
            self._enter(side, stop_price)

    def on_position_closed(self, event) -> None:
        """Submit a queued reversal after the prior position is fully closed."""
        if self._pending_side is None or self._pending_stop_price is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_side
        stop_price = self._pending_stop_price
        self._pending_side = None
        self._pending_stop_price = None
        if not self._is_flat() or self._has_pending():
            return
        self._enter(side, stop_price)

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)):
            return False
        if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return False
        if any(
            order.is_reduce_only
            and order.order_type in (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)
            for order in self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long or self._last_atr is None:
            return self._latch_exit()
        distance = self.config.atr_multiplier * self._last_atr
        stop = entry - distance if is_long else entry + distance
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
            return self._latch_exit()
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=positions[0].quantity,
                trigger_price=self.instrument.make_price(stop),
                trigger_type=TriggerType.LAST_PRICE,
                reduce_only=True,
            ),
        )
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._pending_side = None
        self._pending_stop_price = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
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

    def _enter(self, side: OrderSide, stop_price: float) -> bool:
        assert self.instrument is not None
        if self._last_price is None:
            return False
        quantity = self._qty(self._last_price)
        if quantity is None:
            return False
        order = self.order_factory.market(self.instrument.id, side, quantity)
        self._entry_order_id = order.client_order_id
        self._entry_quantity = quantity
        self._pending_stop_price = stop_price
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

    def on_order_filled(self, event) -> None:
        """Attach the source's fixed stop after the market entry is filled."""
        if (
            event.client_order_id != self._entry_order_id
            or self._entry_quantity is None
            or self._pending_stop_price is None
            or self.instrument is None
        ):
            return
        entry_side = event.order_side
        stop_side = OrderSide.SELL if entry_side == OrderSide.BUY else OrderSide.BUY
        stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=stop_side,
            quantity=self._entry_quantity,
            trigger_price=self.instrument.make_price(self._pending_stop_price),
            trigger_type=TriggerType.LAST_PRICE,
            reduce_only=True,
        )
        self._entry_order_id = None
        self._entry_quantity = None
        self._pending_stop_price = None
        self.submit_order(stop)

    def on_stop(self) -> None:
        self._pending_side = None
        self._pending_stop_price = None
        self._entry_order_id = None
        self._entry_quantity = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._pending_side = None
        self._pending_stop_price = None
        self._entry_order_id = None
        self._entry_quantity = None
        self._last_price = None
        self._last_atr = None
        self._exit_pending = False
