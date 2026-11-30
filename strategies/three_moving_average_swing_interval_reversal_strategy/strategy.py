from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isnan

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
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "three-moving-average-swing-interval-reversal-strategy"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)

@dataclass(frozen=True)
class SignalSnapshot:
    """Return the three completed-bar entry conditions in source order."""

    long_5c1: bool
    long_5c2: bool
    short_5p1: bool

    @property
    def requested_side(self) -> OrderSide | None:
        """Return the final Pine entry side when multiple statements are true."""
        if self.short_5p1:
            return OrderSide.SELL
        if self.long_5c1 or self.long_5c2:
            return OrderSide.BUY
        return None


def evaluate_entry_signals(
    *,
    volume_has_buyer_bias: bool,
    rsi: float,
    prior_rsi: float,
    rsi_slope: float,
    signal: float,
    signal_bias: float,
    signal_slope: float,
    macd: float,
    macd_bias: float,
    macd_slope: float,
    open_: float,
    close: float,
) -> SignalSnapshot:
    """Evaluate the FMZ entry predicates without changing their directions."""
    values = (rsi, prior_rsi, signal, signal_slope, macd, macd_slope)
    if any(isnan(value) for value in values):
        return SignalSnapshot(False, False, False)

    has_no_signal_bias = -signal_bias < signal < signal_bias
    long_5c1 = (
        not volume_has_buyer_bias
        and rsi <= 41.0
        and abs(rsi - prior_rsi) > 1.0
        and has_no_signal_bias
        and rsi_slope > 1.5
        and close > open_
    )
    long_5c2 = (
        volume_has_buyer_bias
        and 45.0 < rsi < 55.0
        and macd_slope > 0.0
        and signal_slope > 0.0
    )
    short_5p1 = macd > macd_bias and macd_slope > 0.0
    return SignalSnapshot(long_5c1, long_5c2, short_5p1)


class _WilderRsi:
    """Maintain Pine's RMA-based RSI from completed close values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Return the current RSI, or None until the initial window is ready."""
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            weight = self.period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.period
            self.average_loss = (self.average_loss * weight + loss) / self.period

        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class _SignalState:
    """Compute the source indicators once for each completed two-hour bar."""

    def __init__(self, config: ThreeMovingAverageSwingIntervalReversalStrategyConfig) -> None:
        self.config = config
        self.closes: deque[float] = deque(maxlen=32)
        self.macds: deque[float] = deque(maxlen=16)
        self.signals: deque[float] = deque(maxlen=2)
        self.rsis: deque[float] = deque(maxlen=config.short_lookback + 1)
        self.buy_volumes: deque[float] = deque(maxlen=config.long_lookback)
        self.sell_volumes: deque[float] = deque(maxlen=config.long_lookback)
        self.rsi = _WilderRsi(14)

    @staticmethod
    def _mean(values: deque[float], period: int) -> float | None:
        if len(values) < period:
            return None
        window = list(values)[-period:]
        return sum(window) / period

    def update(self, bar: Bar) -> SignalSnapshot:
        """Update indicator history and return signals for the current bar."""
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        current_range = high - low
        if current_range == 0.0:
            buy_volume = float("nan")
            sell_volume = float("nan")
        else:
            buy_volume = volume * ((close - low) / current_range)
            sell_volume = volume * ((high - close) / current_range)

        self.closes.append(close)
        fast = self._mean(self.closes, 3)
        slow = self._mean(self.closes, 10)
        macd = None if fast is None or slow is None else fast - slow
        if macd is not None:
            self.macds.append(macd)
        signal = self._mean(self.macds, 16)
        current_rsi = self.rsi.update(close)

        snapshot = SignalSnapshot(False, False, False)
        ready = (
            macd is not None
            and signal is not None
            and len(self.signals) >= 1
            and current_rsi is not None
            and len(self.rsis) >= self.config.short_lookback
            and len(self.buy_volumes) >= self.config.long_lookback
        )
        if ready:
            previous_signal = self.signals[-1]
            previous_macd = self.macds[-2]
            previous_rsi = self.rsis[-1]
            lookback_rsi = self.rsis[-self.config.short_lookback]
            buyer_total = sum(self.buy_volumes)
            seller_total = sum(self.sell_volumes)
            snapshot = evaluate_entry_signals(
                volume_has_buyer_bias=buyer_total > seller_total,
                rsi=current_rsi,
                prior_rsi=lookback_rsi,
                rsi_slope=current_rsi - previous_rsi,
                signal=signal,
                signal_bias=self.config.signal_bias,
                signal_slope=signal - previous_signal,
                macd=macd,
                macd_bias=self.config.macd_bias,
                macd_slope=macd - previous_macd,
                open_=open_,
                close=close,
            )

        if signal is not None:
            self.signals.append(signal)
        if current_rsi is not None:
            self.rsis.append(current_rsi)
        self.buy_volumes.append(buy_volume)
        self.sell_volumes.append(sell_volume)
        return snapshot


class ThreeMovingAverageSwingIntervalReversalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ inputs and defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bias: PositiveFloat = 0.26
    macd_bias: PositiveFloat = 0.7
    short_lookback: PositiveInt = 3
    long_lookback: PositiveInt = 6
    take_profit: PositiveFloat = 2.0
    stop_loss: PositiveFloat = 0.7
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000733596


class ThreeMovingAverageSwingIntervalReversalStrategy(Strategy):
    """Trade the FMZ reversal rules on completed bars with linked price exits.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The legacy fixed quantity of
    1 (2 on reversal) maps to leverage 1 x order_fraction 0.00061133 (1 x 61.133 median
    HYPEUSDT daily close, 2026-05-22..2026-08-20, over 100000). A reversal cancels the
    exits and closes reduce-only first; the new side opens only in
    ``on_position_closed`` once flat with nothing pending. Reduce-only take-profit and
    stop orders are sized from the filled entry quantity; the stop is the loss exit.
    After a restart a position without a resting reduce-only stop gets its stop and
    target rebuilt from ``avg_px_open`` (or is closed via the exit latch when the stop is
    already breached or the record is missing). Shutdown cancels and closes reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    fill-sized exits, restart stop re-creation, exit latch and shutdown close.
    """

    def __init__(self, config: ThreeMovingAverageSwingIntervalReversalStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss < 0.01 or config.take_profit < 0.01:
            raise ValueError("stop_loss and take_profit must be at least 0.01 price units")
        self._validate_config()
        self._signal_state = _SignalState(config)
        self.last_signal = SignalSnapshot(False, False, False)
        self._entry_sides: dict[object, OrderSide] = {}
        self._exit_order_ids: set[object] = set()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None

    def _validate_config(self) -> None:
        required_bars = 10 + 16
        required = self.config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            self._signal_state.update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self.last_signal = self._signal_state.update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        if self._restart_guard(close):
            return
        requested_side = self.last_signal.requested_side
        if requested_side is not None:
            self._submit_entry(requested_side, close)

    def _submit_entry(self, side: OrderSide, close: float) -> None:
        """Submit one managed-size entry; a reversal closes the old side first."""
        if self._entry_sides or self._exit_pending:
            return
        net_position = self.portfolio.net_position(self.config.instrument_id)
        if (net_position > 0 and side == OrderSide.BUY) or (
            net_position < 0 and side == OrderSide.SELL
        ):
            return
        if net_position != 0:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._cancel_exit_orders()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, close)

    def _open(self, side: OrderSide, close: float) -> bool:
        quantity = self._qty(close)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            time_in_force=TimeInForce.GTC,
        )
        self._entry_sides[order.client_order_id] = side
        self.submit_order(order)
        return True

    def on_order_filled(self, event) -> None:
        side = self._entry_sides.get(event.client_order_id)
        if side is not None:
            order = self.cache.order(event.client_order_id)
            if order is not None and not order.is_closed:
                return  # wait for the complete entry fill before sizing exits
            self._entry_sides.pop(event.client_order_id, None)
            filled = order.filled_qty if order is not None else event.last_qty
            price = (
                float(order.avg_px)
                if order is not None and order.avg_px
                else event.last_px.as_double()
            )
            self._submit_exits(side, price, filled)
            return
        if event.client_order_id in self._exit_order_ids:
            self._exit_order_ids.discard(event.client_order_id)
            self._cancel_exit_orders()

    def on_order_rejected(self, event) -> None:
        self._entry_sides.pop(event.client_order_id, None)
        self._exit_order_ids.discard(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        self._entry_sides.pop(event.client_order_id, None)
        self._exit_order_ids.discard(event.client_order_id)

    def _submit_exits(self, entry_side: OrderSide, entry_price: float, quantity) -> None:
        """Place reduce-only limit and stop orders from the actual fill price and quantity."""
        instrument = self.cache.instrument(self.config.instrument_id)
        if instrument is None:
            raise RuntimeError(f"Instrument not found: {self.config.instrument_id}")
        exit_side = OrderSide.SELL if entry_side == OrderSide.BUY else OrderSide.BUY
        direction = 1.0 if entry_side == OrderSide.BUY else -1.0
        take_profit_price = entry_price + direction * self.config.take_profit
        stop_price = entry_price - direction * self.config.stop_loss
        if stop_price <= 0.0:
            # A non-positive stop cannot rest at the venue; close instead of holding unprotected.
            self._latch_exit()
            return
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=instrument.make_price(stop_price),
            time_in_force=TimeInForce.GTC,
            reduce_only=True,
        )
        orders = [stop_order]
        if take_profit_price > 0.0:
            orders.insert(0, self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                price=instrument.make_price(take_profit_price),
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            ))
        self._exit_order_ids.update(order.client_order_id for order in orders)
        for order in orders:
            self.submit_order(order)

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        if self._entry_sides:
            return False  # exits follow the entry fill
        net_position = self.portfolio.net_position(instrument_id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if net_position == 0:
            # Flat: reduce-only legs left by a re-created stop/target are orphans.
            if open_orders and not inflight and all(o.is_reduce_only for o in open_orders):
                for order in open_orders:
                    self.cancel_order(order)
            return False
        if inflight or any(
            o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders
        ):
            return False
        is_long = net_position > 0
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit()
        direction = 1.0 if is_long else -1.0
        stop = entry - direction * float(self.config.stop_loss)
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        self._submit_exits(
            OrderSide.BUY if is_long else OrderSide.SELL, entry, positions[0].quantity,
        )
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.net_position(instrument_id) != 0:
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

    def _cancel_exit_orders(self) -> None:
        """Cancel every live sibling exit before replacement or reversal."""
        for client_order_id in tuple(self._exit_order_ids):
            order = self.cache.order(client_order_id)
            if order is not None and order.is_open:
                self.cancel_order(order)
            else:
                self._exit_order_ids.discard(client_order_id)

    def _qty(self, price: float):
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._cancel_exit_orders()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
