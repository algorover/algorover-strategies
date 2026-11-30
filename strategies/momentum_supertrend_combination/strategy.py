from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "momentum-supertrend-combination"
MIN_STOP_LOSS_PCT = 0.1


def trigger_value(side: OrderSide, high: float, low: float, tick_size: float) -> float:
    """Return the stop-entry trigger placed one tick beyond the signal bar."""
    return high + tick_size if side == OrderSide.BUY else low - tick_size


class _SimpleMovingAverage:
    """Maintain a fixed-size arithmetic mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        if len(self._values) < self.period:
            return None
        return self._sum / self.period

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _PineAtr:
    """Calculate Pine ATR or the source SMA of the true-range series."""

    def __init__(self, period: int, use_wilder: bool) -> None:
        self.period = period
        self.use_wilder = use_wilder
        self.previous_close: float | None = None
        self._seed = _SimpleMovingAverage(period)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low if self.use_wilder else None
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if true_range is None:
            return self.value

        if self.value is None:
            seeded = self._seed.update(true_range)
            if seeded is not None:
                self.value = seeded
        elif self.use_wilder:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        else:
            self.value = self._seed.update(true_range)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._seed.reset()
        self.value = None


class _SignalState:
    """Reproduce the source momentum and carried-band SuperTrend state."""

    def __init__(
        self,
        momentum_length: int,
        atr_period: int,
        atr_multiplier: float,
        change_atr: bool,
    ) -> None:
        self.momentum_length = momentum_length
        self.closes: deque[float] = deque(maxlen=momentum_length + 1)
        self.previous_momentum: float | None = None
        self.atr = _PineAtr(atr_period, use_wilder=change_atr)
        self.atr_multiplier = atr_multiplier
        self.previous_close: float | None = None
        self.up_band: float | None = None
        self.down_band: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, int]:
        """Return long signal, short signal, and trend for one closed bar."""
        self.closes.append(close)
        momentum: float | None = None
        momentum_delta: float | None = None
        if len(self.closes) == self.momentum_length + 1:
            momentum = close - self.closes[0]
            if self.previous_momentum is not None:
                momentum_delta = momentum - self.previous_momentum
            self.previous_momentum = momentum

        atr = self.atr.update(high, low, close)
        previous_trend = self.trend
        if atr is not None:
            midpoint = (high + low) / 2.0
            raw_up = midpoint - self.atr_multiplier * atr
            raw_down = midpoint + self.atr_multiplier * atr
            previous_up = self.up_band if self.up_band is not None else raw_up
            previous_down = self.down_band if self.down_band is not None else raw_down

            if self.previous_close is not None and self.previous_close > previous_up:
                self.up_band = max(raw_up, previous_up)
            else:
                self.up_band = raw_up
            if self.previous_close is not None and self.previous_close < previous_down:
                self.down_band = min(raw_down, previous_down)
            else:
                self.down_band = raw_down

            if self.trend == -1 and close > previous_down:
                self.trend = 1
            elif self.trend == 1 and close < previous_up:
                self.trend = -1

        momentum_long = momentum is not None and momentum_delta is not None and momentum > 0 and momentum_delta > 0
        momentum_short = momentum is not None and momentum_delta is not None and momentum < 0 and momentum_delta < 0
        buy_signal = self.trend == 1 and previous_trend == -1
        sell_signal = self.trend == -1 and previous_trend == 1
        self.previous_close = close
        return momentum_long and buy_signal, momentum_short and sell_signal, self.trend

    def reset(self) -> None:
        self.closes.clear()
        self.previous_momentum = None
        self.atr.reset()
        self.previous_close = None
        self.up_band = None
        self.down_band = None
        self.trend = 1


class MomentumSupertrendCombinationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_length: PositiveInt = 12
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    change_atr: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.767


class MomentumSupertrendCombination(Strategy):
    """Trade source momentum-confirmed SuperTrend reversals with stop entries.

    Managed runtime contract: every opening stop is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A stale stop
    is replaced only after its cancellation is confirmed. An opposite signal places
    a reduce-only stop for the actual position at the same trigger instead of the
    source's combined reverse quantity; the new side opens at market only after
    ``on_position_closed`` proves the account flat with nothing pending. The source
    defines no loss exit; a percent stop from the actual average entry
    (``stop_loss_pct``) is checked on completed bars and latches until actually
    flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MomentumSupertrendCombinationConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            momentum_length=config.momentum_length,
            atr_period=config.atr_period,
            atr_multiplier=config.atr_multiplier,
            change_atr=config.change_atr,
        )
        self._armed: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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

    def _signal_side(self, bar: Bar) -> OrderSide | None:
        long_signal, short_signal, _ = self._update(bar)
        if long_signal:
            return OrderSide.BUY
        if short_signal:
            return OrderSide.SELL
        return None

    def _update(self, bar: Bar) -> tuple[bool, bool, int]:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        side = self._signal_side(bar)
        # Armed stops and deferred reversal entries belong to the bar that produced them.
        self._armed = None
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        # Pine refreshes each named stop entry and cancels it when its signal disappears.
        if side is None or (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        ):
            self.cancel_all_orders(self.config.instrument_id)
            return
        trigger = trigger_value(
            side,
            bar.high.as_double(),
            bar.low.as_double(),
            self.instrument.price_increment.as_double(),
        )
        self._armed = (side, trigger)
        if self._has_pending():
            # Replace the stale stop only after its cancellation is confirmed.
            self.cancel_all_orders(self.config.instrument_id)
            return
        self._submit_armed()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._armed is None:
            return
        if self._exit_pending or self._has_pending():
            return
        self._submit_armed()

    def _submit_armed(self) -> None:
        """Submit this bar's stop: sized opening when flat, reduce-only close when reversing."""
        if self._armed is None or self.instrument is None:
            return
        side, trigger = self._armed
        self._armed = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        trigger_price = self.instrument.make_price(trigger)
        if is_long or is_short:
            # Reversal: the stop only closes the actual position; the new side opens
            # after on_position_closed proves the account flat with nothing pending.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions:
                return
            self._deferred_entry = (side, trigger_price.as_double())
            self.submit_order(
                self.order_factory.stop_market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=positions[0].quantity,
                    trigger_price=trigger_price,
                    reduce_only=True,
                ),
            )
            return
        quantity = self._qty(trigger_price.as_double())
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=trigger_price,
                reduce_only=False,
            ),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._armed = None
        self._exit_pending = False
        self._deferred_entry = None
