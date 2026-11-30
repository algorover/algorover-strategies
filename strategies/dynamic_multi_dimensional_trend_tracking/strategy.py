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
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.events import PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-multi-dimensional-trend-tracking"


class _PineRma:
    """Calculate a Pine-style RMA seeded by an arithmetic mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque()
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineAtr:
    """Calculate Pine ATR as an RMA of true range."""

    def __init__(self, period: int) -> None:
        self._rma = _PineRma(period)
        self.previous_close: float | None = None

    @property
    def value(self) -> float | None:
        return self._rma.value

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        return self._rma.update(true_range)

    def reset(self) -> None:
        self._rma.reset()
        self.previous_close = None


class _PineEma:
    """Calculate Pine EMA with the first source value as its seed."""

    def __init__(self, period: int) -> None:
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


class _PineRsi:
    """Calculate Pine RSI from Wilder-smoothed gains and losses."""

    def __init__(self, period: int) -> None:
        self._gains = _PineRma(period)
        self._losses = _PineRma(period)
        self.previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        average_gain = self._gains.update(max(change, 0.0))
        average_loss = self._losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            self.value = 100.0
        elif average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = average_gain / average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self.previous_close = None
        self.value = None


class _SignalState:
    """Reproduce Pine Supertrend, EMA, RSI, and source signal directions."""

    def __init__(
        self,
        atr_length: int,
        atr_multiplier: float,
        ema_length: int,
        rsi_length: int,
        rsi_oversold: float = 40.0,
        rsi_overbought: float = 60.0,
    ) -> None:
        self.atr = _PineAtr(atr_length)
        self.ema = _PineEma(ema_length)
        self.rsi = _PineRsi(rsi_length)
        self.atr_multiplier = atr_multiplier
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction = 1

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool, float | None, int]:
        """Return long signal, short signal, ATR, and Pine direction."""
        previous_atr = self.atr.value
        atr = self.atr.update(high, low, close)
        ema = self.ema.update(close)
        rsi = self.rsi.update(close)

        if atr is not None:
            midpoint = (high + low) / 2.0
            raw_upper = midpoint + self.atr_multiplier * atr
            raw_lower = midpoint - self.atr_multiplier * atr
            previous_upper = self.upper_band
            previous_lower = self.lower_band

            if previous_lower is not None:
                if not (
                    raw_lower > previous_lower
                    or (
                        self.previous_close is not None
                        and self.previous_close < previous_lower
                    )
                ):
                    raw_lower = previous_lower
            if previous_upper is not None:
                if not (
                    raw_upper < previous_upper
                    or (
                        self.previous_close is not None
                        and self.previous_close > previous_upper
                    )
                ):
                    raw_upper = previous_upper

            if previous_atr is None or self.supertrend is None:
                self.direction = 1
            elif previous_upper is not None and self.supertrend == previous_upper:
                self.direction = -1 if close > raw_upper else 1
            else:
                self.direction = 1 if close < raw_lower else -1
            self.upper_band = raw_upper
            self.lower_band = raw_lower
            self.supertrend = raw_lower if self.direction == -1 else raw_upper

        self.previous_close = close
        ready = atr is not None and rsi is not None
        long_signal = ready and self.direction == 1 and close > ema and rsi > self.rsi_oversold
        short_signal = ready and self.direction == -1 and close < ema and rsi < self.rsi_overbought
        return long_signal, short_signal, atr, self.direction

    def reset(self) -> None:
        self.atr.reset()
        self.ema.reset()
        self.rsi.reset()
        self.previous_close = None
        self.upper_band = None
        self.lower_band = None
        self.supertrend = None
        self.direction = 1


def _exit_prices(
    side: OrderSide,
    signal_close: float,
    atr: float,
    stop_loss_percent: float,
    take_profit_multiplier: float,
) -> tuple[float, float]:
    """Return stop and target prices using the source signal-bar formulas."""
    stop_distance = signal_close * stop_loss_percent / 100.0
    target_distance = atr * take_profit_multiplier
    if side == OrderSide.BUY:
        return signal_close - stop_distance, signal_close + target_distance
    return signal_close + stop_distance, signal_close - target_distance


class DynamicMultiDimensionalTrendTrackingConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 7
    atr_multiplier: PositiveFloat = 0.8
    ema_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    stop_loss_percent: PositiveFloat = 1.0
    take_profit_multiplier: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DynamicMultiDimensionalTrendTracking(Strategy):
    """Trade the source Supertrend, EMA, and RSI conditions one position at a time.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the former percent-of-balance
    ``order_value_percent`` is replaced by ``order_fraction``). The source stop
    and target stay resting reduce-only orders on the actual opened quantity.
    If a completed bar finds a position without a resting protective stop (for
    example after a rejected stop or a restart), the strategy cancels open
    orders and closes reduce-only through a persistent latch until actually
    flat with nothing pending; no entry is made on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, unprotected
    position backstop and exit latch.
    """

    def __init__(self, config: DynamicMultiDimensionalTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            atr_length=config.atr_length,
            atr_multiplier=config.atr_multiplier,
            ema_length=config.ema_length,
            rsi_length=config.rsi_length,
        )
        self._pending_exit_prices: tuple[float, float] | None = None
        self._exit_pending = False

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
        long_signal, short_signal, atr, close = self._update(bar)
        in_position = self._has_open_position()
        if self._exit_pending or (in_position and self._unprotected()):
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position or self._has_pending_orders():
            return
        # Flat with nothing in flight: exit prices of a never-filled entry are stale.
        self._pending_exit_prices = None
        if atr is None:
            return
        if long_signal:
            self._enter(OrderSide.BUY, close, atr)
        elif short_signal:
            self._enter(OrderSide.SELL, close, atr)

    def _update(self, bar: Bar) -> tuple[bool, bool, float | None, float]:
        close = bar.close.as_double()
        long_signal, short_signal, atr, _ = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        return long_signal, short_signal, atr, close

    def _has_open_position(self) -> bool:
        return self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)

    def _unprotected(self) -> bool:
        """Return True when an open position has no resting protective stop."""
        if self._pending_exit_prices is not None or self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            return False
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return not any(order.order_type == OrderType.STOP_MARKET for order in orders)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_exit_prices = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ) or self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_quantity(self, price: float):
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

    def _enter(self, side: OrderSide, close: float, atr: float) -> None:
        assert self.instrument is not None
        quantity = self._entry_quantity(close)
        if quantity is None:
            return
        self._pending_exit_prices = _exit_prices(
            side=side,
            signal_close=close,
            atr=atr,
            stop_loss_percent=self.config.stop_loss_percent,
            take_profit_multiplier=self.config.take_profit_multiplier,
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_position_opened(self, event: PositionOpened) -> None:
        """Place both source exits after the entry position is confirmed open."""
        if (
            event.instrument_id != self.config.instrument_id
            or self.instrument is None
            or self._pending_exit_prices is None
            or self._exit_pending
        ):
            return
        stop_value, target_value = self._pending_exit_prices
        self._pending_exit_prices = None
        exit_side = OrderSide.SELL if event.entry == OrderSide.BUY else OrderSide.BUY
        try:
            stop_price = self.instrument.make_price(stop_value)
            target_price = self.instrument.make_price(target_value)
        except ValueError:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=event.quantity,
                trigger_price=stop_price,
                reduce_only=True,
            ),
        )
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=event.quantity,
                price=target_price,
                reduce_only=True,
            ),
        )

    def on_position_closed(self, event: PositionClosed) -> None:
        """Cancel the sibling exit after either stop or target closes the position."""
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signals.reset()
        self._pending_exit_prices = None
