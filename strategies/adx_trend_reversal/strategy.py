from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderRma:
    """Wilder moving average with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, value: float) -> float | None:
        if not self._ready:
            self._pending.append(value)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _DmiAdx:
    """DMI and ADX values using the Wilder smoothing used by PineScript."""

    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._tr = _WilderRma(di_length)
        self._plus_dm = _WilderRma(di_length)
        self._minus_dm = _WilderRma(di_length)
        self._adx = _WilderRma(adx_smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_high is None:
            self._previous_high = high
            self._previous_low = low
            self._previous_close = close
            return

        assert self._previous_low is not None
        assert self._previous_close is not None
        upward_move = high - self._previous_high
        downward_move = self._previous_low - low
        plus_dm = upward_move if upward_move > downward_move and upward_move > 0.0 else 0.0
        minus_dm = downward_move if downward_move > upward_move and downward_move > 0.0 else 0.0
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        smoothed_tr = self._tr.update(true_range)
        smoothed_plus = self._plus_dm.update(plus_dm)
        smoothed_minus = self._minus_dm.update(minus_dm)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        if smoothed_tr is None or smoothed_plus is None or smoothed_minus is None:
            return

        self.plus_di = 0.0 if smoothed_tr == 0.0 else 100.0 * smoothed_plus / smoothed_tr
        self.minus_di = 0.0 if smoothed_tr == 0.0 else 100.0 * smoothed_minus / smoothed_tr
        denominator = self.plus_di + self.minus_di
        dx = 0.0 if denominator == 0.0 else abs(self.plus_di - self.minus_di) / denominator
        smoothed_adx = self._adx.update(dx)
        if smoothed_adx is not None:
            self.adx = 100.0 * smoothed_adx
            self.initialized = True

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self.initialized = False


def _entry_signal(adx: float, plus_di: float, minus_di: float, threshold: float) -> bool:
    return adx > threshold and plus_di < minus_di


def _exit_signal(adx: float, plus_di: float, minus_di: float, threshold: float) -> bool:
    return adx > threshold and plus_di > minus_di


class AdxTrendReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    di_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    adx_threshold: PositiveFloat = 45.0
    initial_capital: PositiveFloat = 100.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 7


class AdxTrendReversal(Strategy):
    """Long-only DMI reversal strategy migrated from FMZ strategy 426606.

    A long position opens when ADX is above the threshold and DI+ is below DI-.
    It closes when ADX remains above the threshold and DI+ moves above DI-.
    Signals are evaluated on closed two-hour bars, matching the source strategy.
    """

    def __init__(self, config: AdxTrendReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dmi = _DmiAdx(int(config.di_length), int(config.adx_smoothing))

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar)
        if not self._dmi.initialized or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and _exit_signal(
            self._dmi.adx,
            self._dmi.plus_di,
            self._dmi.minus_di,
            self.config.adx_threshold,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and _entry_signal(
            self._dmi.adx,
            self._dmi.plus_di,
            self._dmi.minus_di,
            self.config.adx_threshold,
        ):
            self._enter_long(bar.close.as_double())

    def _advance(self, bar: Bar) -> None:
        self._dmi.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._entry_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _entry_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx-trend-reversal", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="adx-trend-reversal", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._dmi.reset()
