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
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineEma:
    """Calculate a Pine-style EMA seeded by the first available value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _PineAtr:
    """Calculate Pine ATR as a Wilder RMA seeded by a simple TR average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self._seed: deque[float] = deque()
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close

        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._seed.clear()
        self.value = None


class _SignalState:
    """Reproduce the source indicators and return signals for each closed bar."""

    def __init__(
        self,
        st_ema_period: int,
        atr_period: int,
        atr_multiplier: float,
        fast_period: int,
        medium_period: int,
        slow_period: int,
        signal_period: int,
        volume_threshold: float,
    ) -> None:
        self.st_ema = _PineEma(st_ema_period)
        self.atr = _PineAtr(atr_period)
        self.fast_ema = _PineEma(fast_period)
        self.medium_ema = _PineEma(medium_period)
        self.slow_ema = _PineEma(slow_period)
        self.fsignal_ema = _PineEma(signal_period)
        self.atr_multiplier = atr_multiplier
        self.volume_threshold = volume_threshold
        self.previous_close: float | None = None
        self.long_stop: float | None = None
        self.short_stop: float | None = None
        self.direction = 1
        self.direction_history: deque[int] = deque(maxlen=4)
        self.previous_fmacd: float | None = None
        self.previous_smacd: float | None = None
        self.previous_fsignal: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[bool, bool, float | None, float | None]:
        """Return long signal, short signal, long stop, and short stop."""
        st_ema = self.st_ema.update(close)
        atr = self.atr.update(high, low, close)
        fast = self.fast_ema.update(close)
        medium = self.medium_ema.update(close)
        slow = self.slow_ema.update(close)
        fmacd = fast - medium
        smacd = slow - medium
        fsignal = self.fsignal_ema.update(fmacd)

        previous_direction = self.direction
        earlier_directions = tuple(self.direction_history)
        if atr is not None:
            raw_long_stop = st_ema - self.atr_multiplier * atr
            raw_short_stop = st_ema + self.atr_multiplier * atr
            previous_long_stop = (
                self.long_stop if self.long_stop is not None else raw_long_stop
            )
            previous_short_stop = (
                self.short_stop if self.short_stop is not None else raw_short_stop
            )
            if self.previous_close is not None and self.previous_close > previous_long_stop:
                self.long_stop = max(raw_long_stop, previous_long_stop)
            else:
                self.long_stop = raw_long_stop
            if self.previous_close is not None and self.previous_close < previous_short_stop:
                self.short_stop = min(raw_short_stop, previous_short_stop)
            else:
                self.short_stop = raw_short_stop

            if self.direction == -1 and close > previous_short_stop:
                self.direction = 1
            elif self.direction == 1 and close < previous_long_stop:
                self.direction = -1

        crossed = (
            self.previous_fmacd is not None
            and self.previous_smacd is not None
            and (
                (fmacd > smacd and self.previous_fmacd <= self.previous_smacd)
                or (fmacd < smacd and self.previous_fmacd >= self.previous_smacd)
            )
        )
        fsignal_not_falling = (
            self.previous_fsignal is not None and fsignal >= self.previous_fsignal
        )
        long_signal = (
            self.direction == 1
            and previous_direction == -1
            and volume > self.volume_threshold
            and fsignal_not_falling
            and crossed
        )
        short_signal = (
            self.direction == -1
            and previous_direction == 1
            and len(earlier_directions) == 4
            and all(direction == 1 for direction in earlier_directions)
            and crossed
        )

        self.direction_history.append(previous_direction)
        self.previous_close = close
        self.previous_fmacd = fmacd
        self.previous_smacd = smacd
        self.previous_fsignal = fsignal
        return long_signal, short_signal, self.long_stop, self.short_stop

    def reset(self) -> None:
        self.st_ema.reset()
        self.atr.reset()
        self.fast_ema.reset()
        self.medium_ema.reset()
        self.slow_ema.reset()
        self.fsignal_ema.reset()
        self.previous_close = None
        self.long_stop = None
        self.short_stop = None
        self.direction = 1
        self.direction_history.clear()
        self.previous_fmacd = None
        self.previous_smacd = None
        self.previous_fsignal = None


STRATEGY_SLUG = "stem-matcs-combined-momentum"


class StemMatcsCombinedMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_ema_period: PositiveInt = 1
    atr_period: PositiveInt = 95
    atr_multiplier: PositiveFloat = 2.1
    fast_period: PositiveInt = 3
    medium_period: PositiveInt = 9
    slow_period: PositiveInt = 12
    signal_period: PositiveInt = 16
    volume_threshold: float = 200.0
    initial_short_stop_offset: float = 0.0
    initial_long_stop_offset: float = 0.0
    long_stop_adjustment: float = 0.0
    short_stop_adjustment: float = 0.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class StemMatcsCombinedMomentum(Strategy):
    """Trade the source SuperTrend flips and MATCS cross conditions.

    Strategy Refactor V3 (2026-09-26): the fixed one-unit order (1 HYPE) maps to the
    managed capital fraction (median HYPEUSDT daily close 61.133 over the benchmark
    window) and every opening order goes through the shared decision with the Runtime
    exposure snapshot. The source initial stop and per-bar SuperTrend trailing stop stay
    resting reduce-only stop-market orders. A reversal cancels them, closes reduce-only
    first and opens the new side only in ``on_position_closed`` once flat with nothing
    pending. A position without a strategy position record, or without a computable
    stop and no resting stop (e.g. after a restart), latches cancel + reduce-only close
    until flat with nothing pending.
    """

    def __init__(self, config: StemMatcsCombinedMomentumConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        for name in ("initial_short_stop_offset", "initial_long_stop_offset",
                     "long_stop_adjustment", "short_stop_adjustment"):
            if getattr(config, name) < 0.0:
                raise ValueError(f"{name} must be >= 0")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            st_ema_period=config.st_ema_period,
            atr_period=config.atr_period,
            atr_multiplier=config.atr_multiplier,
            fast_period=config.fast_period,
            medium_period=config.medium_period,
            slow_period=config.slow_period,
            signal_period=config.signal_period,
            volume_threshold=config.volume_threshold,
        )
        self._pending_initial_stop: float | None = None
        self._latest_long_stop: float | None = None
        self._latest_short_stop: float | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_inflight():
            return

        if in_position and not self._replace_trailing_stop(is_long):
            # Unprotected position (e.g. restart without a record or stop): close it.
            self._latch_exit(True)
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            self._reverse_or_enter(OrderSide.BUY, close, close - self.config.initial_long_stop_offset, is_short)
        elif short_signal and not is_short:
            self._reverse_or_enter(OrderSide.SELL, close, close + self.config.initial_short_stop_offset, is_long)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        long_signal, short_signal, long_stop, short_stop = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        self._latest_long_stop = long_stop
        self._latest_short_stop = short_stop
        return long_signal, short_signal

    def _has_inflight(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reverse_or_enter(
        self,
        side: OrderSide,
        price: float,
        initial_stop: float,
        has_opposite_position: bool,
    ) -> None:
        if has_opposite_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, price, initial_stop)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price, initial_stop)

    def _open(self, side: OrderSide, price: float, initial_stop: float) -> None:
        self._pending_initial_stop = initial_stop
        if not self._enter(side, price):
            self._pending_initial_stop = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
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

    def on_position_opened(self, event: PositionOpened) -> None:
        """Place the one-shot source stop after an entry becomes a position."""
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        if self._pending_initial_stop is None:
            return
        side = OrderSide.SELL if event.entry == OrderSide.BUY else OrderSide.BUY
        self._submit_stop(side, event.quantity, self._pending_initial_stop)
        self._pending_initial_stop = None

    def _replace_trailing_stop(self, is_long: bool) -> bool:
        """Replace the resting stop; False when the position is left unprotected."""
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        raw_stop = self._latest_long_stop if is_long else self._latest_short_stop
        if raw_stop is None:
            return self._has_resting_stop()
        adjustment = (
            self.config.long_stop_adjustment
            if is_long
            else self.config.short_stop_adjustment
        )
        stop_price = raw_stop - adjustment if is_long else raw_stop + adjustment
        self.cancel_all_orders(self.config.instrument_id)
        side = OrderSide.SELL if is_long else OrderSide.BUY
        return self._submit_stop(side, positions[0].quantity, stop_price)

    def _has_resting_stop(self) -> bool:
        return any(
            order.is_reduce_only
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_stop(self, side: OrderSide, quantity, stop_price: float) -> bool:
        assert self.instrument is not None
        try:
            trigger_price = self.instrument.make_price(stop_price)
        except ValueError:
            return False
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=trigger_price,
                reduce_only=True,
            ),
        )
        return True

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._pending_initial_stop = None
        self._latest_long_stop = None
        self._latest_short_stop = None
        self._exit_pending = False
        self._deferred_entry = None
