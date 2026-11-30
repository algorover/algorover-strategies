from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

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


class _WilderRma:
    """Pine-compatible Wilder moving average used by DMI and ADX."""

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


@dataclass(frozen=True)
class _DmiSnapshot:
    """Return structure for one DMI update."""

    plus_di: float
    minus_di: float
    adx: float
    long_cross: bool
    short_cross: bool
    initialized: bool


class _DmiAdx:
    """Compute the same directional movement series used by Pine ``ta.dmi``."""

    def __init__(self, dmi_length: int, adx_smoothing: int) -> None:
        self._tr = _WilderRma(dmi_length)
        self._plus = _WilderRma(dmi_length)
        self._minus = _WilderRma(dmi_length)
        self._adx = _WilderRma(adx_smoothing)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_plus_di: float | None = None
        self._prev_minus_di: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> _DmiSnapshot:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return self._snapshot(False, False)

        assert self._prev_low is not None
        assert self._prev_close is not None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        smoothed_tr = self._tr.update(true_range)
        smoothed_plus = self._plus.update(plus_dm)
        smoothed_minus = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if smoothed_tr is None or smoothed_plus is None or smoothed_minus is None:
            return self._snapshot(False, False)

        previous_plus = self.plus_di
        previous_minus = self.minus_di
        self.plus_di = 0.0 if smoothed_tr == 0.0 else 100.0 * smoothed_plus / smoothed_tr
        self.minus_di = 0.0 if smoothed_tr == 0.0 else 100.0 * smoothed_minus / smoothed_tr
        denominator = self.plus_di + self.minus_di
        dx = 0.0 if denominator == 0.0 else abs(self.plus_di - self.minus_di) / denominator
        smoothed_adx = self._adx.update(dx)

        long_cross = (
            self._prev_plus_di is not None
            and self._prev_minus_di is not None
            and previous_plus <= previous_minus
            and self.plus_di > self.minus_di
        )
        short_cross = (
            self._prev_plus_di is not None
            and self._prev_minus_di is not None
            and previous_plus >= previous_minus
            and self.plus_di < self.minus_di
        )
        self._prev_plus_di = self.plus_di
        self._prev_minus_di = self.minus_di
        if smoothed_adx is not None:
            self.adx = 100.0 * smoothed_adx
            self.initialized = True
        return self._snapshot(long_cross, short_cross)

    def _snapshot(self, long_cross: bool, short_cross: bool) -> _DmiSnapshot:
        return _DmiSnapshot(
            plus_di=self.plus_di,
            minus_di=self.minus_di,
            adx=self.adx,
            long_cross=long_cross,
            short_cross=short_cross,
            initialized=self.initialized,
        )

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_plus_di = None
        self._prev_minus_di = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self.initialized = False


def _entry_signal(snapshot: _DmiSnapshot, threshold: float) -> Literal["long", "short"] | None:
    """Return the FMZ entry direction, or ``None`` when the ADX gate fails."""

    if not snapshot.initialized or snapshot.adx <= threshold:
        return None
    if snapshot.long_cross:
        return "long"
    if snapshot.short_cross:
        return "short"
    return None


def _risk_prices(
    side: Literal["long", "short"],
    entry_price: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Return ``(stop_price, take_profit_price)`` from the average entry price."""

    if side == "long":
        return (
            entry_price * (1.0 - stop_loss_pct / 100.0),
            entry_price * (1.0 + take_profit_pct / 100.0),
        )
    return (
        entry_price * (1.0 + stop_loss_pct / 100.0),
        entry_price * (1.0 - take_profit_pct / 100.0),
    )


def _risk_exit_hit(
    side: Literal["long", "short"],
    open_price: float,
    high: float,
    low: float,
    stop_price: float,
    take_profit_price: float,
) -> bool:
    """Return whether either Pine stop or limit level was crossed by the bar."""

    del open_price
    if side == "long":
        return low <= stop_price or high >= take_profit_price
    return high >= stop_price or low <= take_profit_price


class DmiAdxCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dmi_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 3.0
    order_fraction: PositiveFloat = 5.0 / 6.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96
    warmup_days: PositiveInt = 10


class DmiAdxCrossover(Strategy):
    """Trade DMI crossovers gated by ADX with fixed percentage risk exits.

    The source declares ``adxLength`` but does not pass it to ``ta.dmi``. The
    field remains configurable to preserve the FMZ input contract while signal
    calculation intentionally uses only ``dmi_length`` and ``adx_smoothing``.
    """

    def __init__(self, config: DmiAdxCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100 or not 0 < config.take_profit_pct < 100:
            raise ValueError("stop and target percentages must be between 0 and 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dmi = _DmiAdx(int(config.dmi_length), int(config.adx_smoothing))
        self._active_side: Literal["long", "short"] | None = None
        self._entry_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._dmi.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        snapshot = self._dmi.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        self._sync_position(is_long, is_short)
        if self._exit_pending or self._risk_exit_required(bar, is_long, is_short):
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if not snapshot.initialized or self._has_pending():
            return

        signal = _entry_signal(snapshot, float(self.config.adx_threshold))
        close = bar.close.as_double()
        if signal == "long" and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif signal == "short" and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _sync_position(self, is_long: bool, is_short: bool) -> None:
        side: Literal["long", "short"] | None = "long" if is_long else "short" if is_short else None
        if side is None:
            self._active_side = None
            self._entry_price = None
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            self._entry_price = float(positions[0].avg_px_open)
            self._active_side = side

    def _risk_exit_required(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        if not is_long and not is_short:
            return False
        if self._entry_price is None:
            return True
        side: Literal["long", "short"] = "long" if is_long else "short"
        stop_price, take_profit_price = _risk_prices(
            side,
            self._entry_price,
            float(self.config.stop_loss_pct),
            float(self.config.take_profit_pct),
        )
        return _risk_exit_hit(
            side,
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            stop_price,
            take_profit_price,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug="dmi-adx-crossover", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dmi-adx-crossover", instrument_id=str(self.config.instrument_id),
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
        self._dmi.reset()
        self._active_side = None
        self._entry_price = None
