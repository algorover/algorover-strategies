from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "double-reversal-rsi-momentum"


class _RollingSma:
    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self._values) == self._values.maxlen

    @property
    def value(self) -> float:
        return sum(self._values) / len(self._values)

    def update(self, value: float) -> None:
        self._values.append(value)


class _WilderRsi:
    """Pine-compatible RSI for an arbitrary numeric source."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._previous: float | None = None
        self._average_gain = 0.0
        self._average_loss = 0.0
        self._changes = 0
        self.value = 50.0
        self.initialized = False

    def update(self, value: float) -> None:
        if self._previous is None:
            self._previous = value
            return
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._changes += 1
        if self._changes <= self._period:
            self._average_gain += gain
            self._average_loss += loss
            if self._changes < self._period:
                return
            self._average_gain /= self._period
            self._average_loss /= self._period
        else:
            self._average_gain = (
                self._average_gain * (self._period - 1) + gain
            ) / self._period
            self._average_loss = (
                self._average_loss * (self._period - 1) + loss
            ) / self._period
        self.initialized = True
        if self._average_loss == 0.0:
            self.value = 100.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            ratio = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + ratio)


class _DoubleReversalSignal:
    """Stateful translation of the two persistent Pine signal functions."""

    def __init__(
        self,
        *,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        rsi_length: int,
        roc_length: int,
        buy_zone: float,
        sell_zone: float,
        reverse: bool,
    ) -> None:
        self._length = length
        self._level = level
        self._roc_length = roc_length
        self._buy_zone = buy_zone
        self._sell_zone = sell_zone
        self._reverse = reverse
        self._closes: deque[float] = deque(maxlen=max(roc_length + 1, 3))
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._fast = _RollingSma(k_smoothing)
        self._slow = _RollingSma(d_length)
        self._rsi = _WilderRsi(rsi_length)
        self.reversal_position = 0
        self.rsi_position = 0

    def update(self, *, high: float, low: float, close: float) -> int | None:
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)

        if len(self._highs) == self._length:
            lowest = min(self._lows)
            highest = max(self._highs)
            raw_k = 50.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._fast.update(raw_k)
            if self._fast.initialized:
                self._slow.update(self._fast.value)

        if len(self._closes) > self._roc_length:
            previous = self._closes[-self._roc_length - 1]
            roc = 0.0 if previous == 0.0 else 100.0 * (close - previous) / previous
            self._rsi.update(roc)

        if self._slow.initialized and len(self._closes) >= 3:
            fast = self._fast.value
            slow = self._slow.value
            if (
                self._closes[-3] < self._closes[-2]
                and close > self._closes[-2]
                and fast < slow
                and fast > self._level
            ):
                self.reversal_position = 1
            elif (
                self._closes[-3] > self._closes[-2]
                and close < self._closes[-2]
                and fast > slow
                and fast < self._level
            ):
                self.reversal_position = -1

        if self._rsi.initialized:
            if self._rsi.value < self._buy_zone:
                self.rsi_position = -1
            elif self._rsi.value > self._sell_zone:
                self.rsi_position = 1

        if not self._slow.initialized or not self._rsi.initialized:
            return None
        signal = self.reversal_position if self.reversal_position == self.rsi_position else 0
        return -signal if self._reverse else signal


class DoubleReversalRsiMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    rsi_length: PositiveInt = 20
    roc_length: PositiveInt = 20
    buy_zone: PositiveFloat = 30.0
    sell_zone: PositiveFloat = 70.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DoubleReversalRsiMomentum(Strategy):
    """Combine persistent 123 reversal and RSI-on-ROC states.

    This ports FMZ strategy 427883 on two-hour bars. A position is held only
    while both component states agree, matching the source's per-bar close-all
    behavior when the combined signal is neutral.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. An opposite
    combined signal closes reduce-only first and opens the new side only from
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DoubleReversalRsiMomentumConfig) -> None:
        super().__init__(config)
        if config.buy_zone >= config.sell_zone:
            raise ValueError("buy_zone must be below sell_zone")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> _DoubleReversalSignal:
        return _DoubleReversalSignal(
            length=int(self.config.length),
            k_smoothing=int(self.config.k_smoothing),
            d_length=int(self.config.d_length),
            level=float(self.config.level),
            rsi_length=int(self.config.rsi_length),
            roc_length=int(self.config.roc_length),
            buy_zone=float(self.config.buy_zone),
            sell_zone=float(self.config.sell_zone),
            reverse=self.config.reverse,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return
        if signal == 0:
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if (signal == 1 and is_long) or (signal == -1 and is_short):
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> int | None:
        return self._signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signal = self._new_signal()
