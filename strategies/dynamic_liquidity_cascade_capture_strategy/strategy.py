from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineSma:
    """Simple moving average that remains unavailable until its window is full."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)


class _PineEma:
    """Pine-compatible EMA seeded by the first source value."""

    def __init__(self, period: int) -> None:
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value


class _WilderRma:
    """Pine-compatible Wilder average with an SMA seed."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
        else:
            self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value


class _PineAtr:
    """True range smoothed with Pine's Wilder convention."""

    def __init__(self, period: int) -> None:
        self._rma = _WilderRma(period)
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        return self._rma.update(true_range)


class _CascadeSignals:
    """Calculate the source signals and preserve its latched valuewhen behavior.

    The source comment calls for consecutive events, but its three valuewhen
    expressions become permanently true after any three long-liquidation
    occurrences. This state machine intentionally preserves that behavior.
    """

    def __init__(self, sma_length: int, ema_length: int, extreme_length: int) -> None:
        self._sma = _PineSma(sma_length)
        self._ema = _PineEma(ema_length)
        self._distances: deque[float] = deque(maxlen=extreme_length)
        self.long_liquidation_count = 0
        self.distance: float | None = None

    def update(self, close: float) -> tuple[bool, bool, bool]:
        sma = self._sma.update(close)
        ema = self._ema.update(close)
        if sma is None:
            return False, False, False
        average_line = (sma + ema) / 2.0
        distance = ((close - average_line) / average_line) * 100.0
        self.distance = distance
        self._distances.append(distance)
        short_liquidation = distance == max(self._distances) and distance > 0.0
        long_liquidation = distance == min(self._distances) and distance < 0.0
        if long_liquidation:
            self.long_liquidation_count += 1
        return (
            self.long_liquidation_count >= 3,
            short_liquidation,
            long_liquidation,
        )


def trailing_stop_exit(close: float, atr: float, multiplier: float) -> bool:
    """Evaluate the source trailing-stop formula exactly.

    The source compares close with close minus a positive ATR distance, so this
    condition cannot trigger for ordinary positive ATR values.
    """

    trailing_stop = close - multiplier * atr
    return close < trailing_stop


STRATEGY_SLUG = "dynamic-liquidity-cascade-capture-strategy"


def _stop_hit(avg_entry_price: float | None, low: float, stop_loss_pct: float) -> bool:
    """Long stop from the actual average fill; an unknown entry price fails closed."""
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)


class DynamicLiquidityCascadeCaptureConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 15
    ema_length: PositiveInt = 30
    extreme_length: PositiveInt = 89
    rebound_threshold: float = -1.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicLiquidityCascadeCapture(Strategy):
    """Enter long after three downside distance extremes and close on recovery.

    Signals use daily close bars, a 15-period SMA, a 30-period EMA, and rolling
    89-observation distance extremes. Exits preserve the source's technical
    rebound, opposite extreme, and literal ATR trailing-stop conditions.

    Managed runtime: one long position sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot. The literal ATR condition cannot
    trigger for positive ATR, so a ``stop_loss_pct`` stop from the actual
    average fill latches a reduce-only exit until flat with no orders.
    """

    def __init__(self, config: DynamicLiquidityCascadeCaptureConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _CascadeSignals(
            int(config.sma_length),
            int(config.ema_length),
            int(config.extreme_length),
        )
        self._atr = _PineAtr(int(config.atr_length))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_condition, should_exit = self._advance(bar)
        instrument_id = self.config.instrument_id
        net_position = self.portfolio.net_position(instrument_id)
        if self._exit_pending or (net_position > 0 and self._stop_required(bar)):
            self._latch_risk_exit()
            return
        if self._has_pending():
            return
        if net_position > 0 and should_exit:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if net_position == 0 and buy_condition and not should_exit:
            self._enter(bar.close.as_double())

    def _latch_risk_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        buy_condition, short_liquidation, _ = self._signals.update(close)
        atr = self._atr.update(bar.high.as_double(), bar.low.as_double(), close)
        distance = self._signals.distance
        if distance is None:
            return buy_condition, False
        rebound = distance > float(self.config.rebound_threshold)
        atr_exit = atr is not None and trailing_stop_exit(
            close,
            atr,
            float(self.config.atr_multiplier),
        )
        return buy_condition, rebound or short_liquidation or atr_exit

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signals = _CascadeSignals(
            int(self.config.sma_length),
            int(self.config.ema_length),
            int(self.config.extreme_length),
        )
        self._atr = _PineAtr(int(self.config.atr_length))
