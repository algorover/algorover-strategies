from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


SignalSide = Literal[-1, 0, 1]


class PineRma:
    """Calculate a Pine-style recursive moving average with an SMA seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class PineEma:
    """Calculate an EMA with the source-compatible SMA seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []
        self._alpha = 2.0 / (length + 1.0)

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceAdx:
    """Reproduce ta.dmi directional movement and two-stage ADX smoothing."""

    def __init__(self, directional_length: int, smoothing_length: int) -> None:
        self._true_range = PineRma(directional_length)
        self._plus_dm = PineRma(directional_length)
        self._minus_dm = PineRma(directional_length)
        self._adx = PineRma(smoothing_length)
        self.value: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            self._remember(high, low, close)
            return None
        assert self._previous_high is not None
        assert self._previous_low is not None
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        up = high - self._previous_high
        down = self._previous_low - low
        smoothed_range = self._true_range.update(true_range)
        smoothed_plus = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
        smoothed_minus = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
        self._remember(high, low, close)
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None
        plus = 100.0 * smoothed_plus / smoothed_range if smoothed_range else 0.0
        minus = 100.0 * smoothed_minus / smoothed_range if smoothed_range else 0.0
        denominator = plus + minus
        dx = 100.0 * abs(plus - minus) / (denominator if denominator else 1.0)
        self.value = self._adx.update(dx)
        return self.value

    def _remember(self, high: float, low: float, close: float) -> None:
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._true_range.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self.value = None
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None


class SourceAtr:
    """Calculate Pine ATR from true range and Wilder smoothing."""

    def __init__(self, length: int) -> None:
        self._average = PineRma(length)
        self.value: float | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        self.value = self._average.update(true_range)
        return self.value

    def reset(self) -> None:
        self._average.reset()
        self.value = None
        self._previous_close = None


def source_signal(
    *,
    short_efi: float,
    previous_short_efi: float,
    long_efi: float,
    adx: float,
    open_price: float,
    channel_high: float,
    channel_low: float,
    trigger_average: float,
    adx_threshold: float,
) -> SignalSide:
    """Return the source long, short, or neutral signal for one completed bar."""
    buy = (
        long_efi > 0.0
        and short_efi < 0.0
        and previous_short_efi < short_efi
        and adx >= adx_threshold
        and open_price < channel_high
        and trigger_average >= channel_low
    )
    if buy:
        return 1
    sell = (
        long_efi < 0.0
        and short_efi > 0.0
        and previous_short_efi > short_efi
        and adx >= adx_threshold
        and open_price > channel_low
        and trigger_average <= channel_high
    )
    return -1 if sell else 0


def protection_prices(
    side: SignalSide,
    signal_high: float,
    signal_low: float,
    atr: float,
    stop_atr_multiple: float,
    target_atr_multiple: float,
) -> tuple[float, float]:
    """Return source (target, stop) prices frozen on the signal bar."""
    if side == 1:
        return (
            signal_high + atr * target_atr_multiple,
            signal_low - atr * stop_atr_multiple,
        )
    if side == -1:
        return (
            signal_low - atr * target_atr_multiple,
            signal_high + atr * stop_atr_multiple,
        )
    raise ValueError("side must represent an entry")


class AdxEfi50MovingAverageChannelPullbackStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 427279."""

    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 50
    trigger_period: PositiveInt = 10
    efi_short_period: PositiveInt = 15
    efi_long_period: PositiveInt = 120
    adx_period: PositiveInt = 20
    adx_smoothing_period: PositiveInt = 20
    adx_threshold: PositiveFloat = 20.0
    atr_period: PositiveInt = 14
    stop_atr_multiple: PositiveFloat = 8.0
    target_atr_multiple: PositiveFloat = 4.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 6
    trade_start_ns: PositiveInt = 1


class AdxEfi50MovingAverageChannelPullbackStrategy(Strategy):
    """Hourly ADX and EFI trend pullback strategy with ATR protection."""

    def __init__(self, config: AdxEfi50MovingAverageChannelPullbackStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.channel_high = PineEma(config.channel_period)
        self.channel_low = PineEma(config.channel_period)
        self.trigger_average = PineRma(config.trigger_period)
        self.short_efi = PineRma(config.efi_short_period)
        self.long_efi = PineRma(config.efi_long_period)
        self.adx = SourceAdx(config.adx_period, config.adx_smoothing_period)
        self.atr = SourceAtr(config.atr_period)
        self._previous_close: float | None = None
        self._previous_short_efi: float | None = None
        self._pending_side: SignalSide = 0
        self._pending_price: float | None = None
        self._pending_protection: tuple[float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        channel_high = self.channel_high.update(high)
        channel_low = self.channel_low.update(low)
        trigger_average = self.trigger_average.update((high + low + close) / 3.0)
        adx = self.adx.update(high, low, close)
        atr = self.atr.update(high, low, close)
        previous_short_efi = self._previous_short_efi
        short_efi: float | None = None
        long_efi: float | None = None
        if self._previous_close is not None:
            force = (close - self._previous_close) * volume
            short_efi = self.short_efi.update(force)
            long_efi = self.long_efi.update(force)
        self._previous_close = close
        if short_efi is not None:
            self._previous_short_efi = short_efi
        values = (
            short_efi,
            previous_short_efi,
            long_efi,
            adx,
            atr,
            channel_high,
            channel_low,
            trigger_average,
        )
        if not allow_orders or any(value is None for value in values):
            return
        if self._has_inflight_orders() or self._pending_side != 0:
            return
        assert short_efi is not None
        assert previous_short_efi is not None
        assert long_efi is not None
        assert adx is not None
        assert atr is not None
        assert channel_high is not None
        assert channel_low is not None
        assert trigger_average is not None
        target = source_signal(
            short_efi=short_efi,
            previous_short_efi=previous_short_efi,
            long_efi=long_efi,
            adx=adx,
            open_price=open_price,
            channel_high=channel_high,
            channel_low=channel_low,
            trigger_average=trigger_average,
            adx_threshold=float(self.config.adx_threshold),
        )
        if target == 0 or target == self._current_side():
            return
        self._pending_side = target
        self._pending_price = close
        self._pending_protection = protection_prices(
            target,
            high,
            low,
            atr,
            float(self.config.stop_atr_multiple),
            float(self.config.target_atr_multiple),
        )
        if self._current_side() == 0:
            self._submit_entry(target, close)
            return
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, target: SignalSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx-efi-50-moving-average-channel-pullback", error=exc, instrument_id=str(self.config.instrument_id))
            self._clear_pending_entry()
            return
        emit_order_sizing_approved(strategy_slug="adx-efi-50-moving-average-channel-pullback", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_position_opened(self, event) -> None:
        """Attach the signal bar stop and target after the market entry fills."""
        if (
            event.instrument_id != self.config.instrument_id
            or self.instrument is None
            or self._pending_protection is None
        ):
            return
        target_price, stop_price = self._pending_protection
        side: SignalSide = 1 if event.signed_qty > 0.0 else -1
        exit_side = OrderSide.SELL if side == 1 else OrderSide.BUY
        target_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.quantity,
            price=self.instrument.make_price(target_price),
            reduce_only=True,
        )
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        self.submit_order(target_order, position_id=event.position_id)
        self.submit_order(stop_order, position_id=event.position_id)
        self._clear_pending_entry()

    def on_position_closed(self, event) -> None:
        """Cancel sibling protection and complete a queued source reversal."""
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        if self._pending_side != 0:
            if self._pending_price is not None:
                self._submit_entry(self._pending_side, self._pending_price)

    def _clear_pending_entry(self) -> None:
        self._pending_side = 0
        self._pending_price = None
        self._pending_protection = None

    def on_stop(self) -> None:
        self._clear_pending_entry()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.channel_high.reset()
        self.channel_low.reset()
        self.trigger_average.reset()
        self.short_efi.reset()
        self.long_efi.reset()
        self.adx.reset()
        self.atr.reset()
        self._previous_close = None
        self._previous_short_efi = None
        self._clear_pending_entry()
