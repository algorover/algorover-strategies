"""ATR trailing-stop crossover strategy migrated from FMZ 474865."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-trend-following-atr-multi-period"


def _true_ranges(highs: list[float], lows: list[float], closes: list[float]) -> list[float]:
    """Return true ranges, using high-low for the first bar."""
    if not closes:
        return []
    result = [highs[0] - lows[0]]
    for index in range(1, len(closes)):
        result.append(
            max(
                highs[index] - lows[index],
                abs(highs[index] - closes[index - 1]),
                abs(lows[index] - closes[index - 1]),
            ),
        )
    return result


def _atr_series(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int,
) -> list[float | None]:
    """Return Pine-compatible ATR values using Wilder's RMA smoothing."""
    true_ranges = _true_ranges(highs, lows, closes)
    result: list[float | None] = [None] * len(true_ranges)
    if len(true_ranges) < period:
        return result

    previous = sum(true_ranges[:period]) / period
    result[period - 1] = previous
    for index in range(period, len(true_ranges)):
        previous = (previous * (period - 1) + true_ranges[index]) / period
        result[index] = previous
    return result


def evaluate_signals(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    key_value: float,
    atr_period: int,
    use_heikin_ashi: bool,
) -> list[tuple[bool, bool, float | None]]:
    """Return ``(buy, sell, trailing_stop)`` for every completed source bar."""
    if not (len(opens) == len(highs) == len(lows) == len(closes)):
        raise ValueError("OHLC series must have equal lengths")
    if atr_period < 1:
        raise ValueError("ATR period must be positive")

    sources = [
        (open_ + high + low + close) / 4.0 if use_heikin_ashi else close
        for open_, high, low, close in zip(opens, highs, lows, closes, strict=True)
    ]
    atr_values = _atr_series(highs, lows, closes, atr_period)
    stops: list[float | None] = [None] * len(closes)
    signals: list[tuple[bool, bool, float | None]] = []

    for index, (source, atr_value) in enumerate(zip(sources, atr_values, strict=True)):
        if atr_value is None:
            signals.append((False, False, None))
            continue

        previous_stop = stops[index - 1] if index else None
        previous_stop_value = previous_stop if previous_stop is not None else 0.0
        loss = key_value * atr_value
        previous_source = sources[index - 1] if index else source

        if source > previous_stop_value and previous_source > previous_stop_value:
            stop = max(previous_stop_value, source - loss)
        elif source < previous_stop_value and previous_source < previous_stop_value:
            stop = min(previous_stop_value, source + loss)
        elif source > previous_stop_value:
            stop = source - loss
        else:
            stop = source + loss
        stops[index] = stop

        comparable_previous_stop = stops[index - 1] if index else None
        buy = bool(
            comparable_previous_stop is not None
            and source > stop
            and previous_source <= comparable_previous_stop
        )
        sell = bool(
            comparable_previous_stop is not None
            and source < stop
            and previous_source >= comparable_previous_stop
        )
        signals.append((buy, sell, stop))

    return signals


class DynamicTrendFollowingAtrMultiPeriodStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    key_value: PositiveInt = 9
    atr_period: PositiveInt = 3
    use_heikin_ashi: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DynamicTrendFollowingAtrMultiPeriodStrategy(Strategy):
    """Flip between long and short positions on ATR trailing-stop crossovers.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A flip closes reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with no pending orders. A percent stop
    from the actual average fill, checked on completed bars, latches an exit (cancel open
    orders, keep closing reduce-only) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replacing the fixed
    buy/sell quantities), stop_loss_pct, close-then-open flip and exit latch.
    """

    def __init__(self, config: DynamicTrendFollowingAtrMultiPeriodStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=max(int(config.atr_period) * 20, 256))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position:
            entry = self._average_entry()
            if entry is None or self.stop_loss_hit(
                long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
                average_entry=entry, stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                # Stop, or a net position without a strategy position record: exit, no entry.
                self._latch_exit(True)
                return
        if len(self._bars) < int(self.config.atr_period) + 1 or self._has_pending_orders():
            return

        bars = list(self._bars)
        buy, sell, _ = evaluate_signals(
            [item.open.as_double() for item in bars],
            [item.high.as_double() for item in bars],
            [item.low.as_double() for item in bars],
            [item.close.as_double() for item in bars],
            key_value=float(self.config.key_value),
            atr_period=int(self.config.atr_period),
            use_heikin_ashi=self.config.use_heikin_ashi,
        )[-1]
        close = bar.close.as_double()
        if buy and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, closing=is_short)
        elif sell and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, closing=is_long)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _flip_or_enter(self, side: OrderSide, price: float, *, closing: bool) -> None:
        if closing:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    @staticmethod
    def stop_loss_hit(
        *, long: bool, high: float, low: float, average_entry: float, stop_loss_pct: float,
    ) -> bool:
        """Return whether a completed bar reached the percent stop from the average fill."""
        if long:
            return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy has an open or in-flight order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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
        self._bars.clear()
        self._exit_pending = False
        self._deferred_entry = None
