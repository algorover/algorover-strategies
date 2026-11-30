from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import PositiveFloat, PositiveInt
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


def trade_state(
    previous: int,
    plus_di: float,
    minus_di: float,
    macd_line: float,
    signal_line: float,
) -> int:
    """Return the persistent FMZ trade state for a completed bar."""
    if plus_di > minus_di and macd_line > signal_line:
        return 1
    if minus_di > plus_di and signal_line > macd_line:
        return -1
    return previous


def stop_triggered(
    *,
    trade: int,
    close: float,
    previous_close: float,
    stop_loss_price: float,
) -> bool:
    """Apply the source strategy's absolute one-bar price stop condition."""
    if trade == 1:
        return close < previous_close - stop_loss_price
    if trade == -1:
        return close > previous_close + stop_loss_price
    return False


class _Ema:
    """Minimal Pine-compatible EMA seeded with a simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


@dataclass
class _DmiValue:
    plus_di: float
    minus_di: float
    adx: float | None


class _Dmi:
    """Wilder DMI/ADX state using the source length and smoothing periods."""

    def __init__(self, length: int, smoothing: int) -> None:
        self.length = length
        self.smoothing = smoothing
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._tr_seed: list[float] = []
        self._plus_seed: list[float] = []
        self._minus_seed: list[float] = []
        self._tr_rma: float | None = None
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._dx_seed: list[float] = []
        self._adx: float | None = None

    def update(self, high: float, low: float, close: float) -> _DmiValue | None:
        if self._previous_close is None:
            self._set_previous(high, low, close)
            return None

        assert self._previous_high is not None
        assert self._previous_low is not None
        up = high - self._previous_high
        down = self._previous_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        self._set_previous(high, low, close)

        if self._tr_rma is None:
            self._tr_seed.append(true_range)
            self._plus_seed.append(plus_dm)
            self._minus_seed.append(minus_dm)
            if len(self._tr_seed) < self.length:
                return None
            self._tr_rma = sum(self._tr_seed) / self.length
            self._plus_rma = sum(self._plus_seed) / self.length
            self._minus_rma = sum(self._minus_seed) / self.length
        else:
            alpha = 1.0 / self.length
            self._tr_rma = alpha * true_range + (1.0 - alpha) * self._tr_rma
            assert self._plus_rma is not None
            assert self._minus_rma is not None
            self._plus_rma = alpha * plus_dm + (1.0 - alpha) * self._plus_rma
            self._minus_rma = alpha * minus_dm + (1.0 - alpha) * self._minus_rma

        if self._tr_rma <= 0.0:
            plus_di = 0.0
            minus_di = 0.0
        else:
            assert self._plus_rma is not None
            assert self._minus_rma is not None
            plus_di = 100.0 * self._plus_rma / self._tr_rma
            minus_di = 100.0 * self._minus_rma / self._tr_rma
        denominator = plus_di + minus_di
        dx = 0.0 if denominator == 0.0 else 100.0 * abs(plus_di - minus_di) / denominator
        if self._adx is None:
            self._dx_seed.append(dx)
            if len(self._dx_seed) == self.smoothing:
                self._adx = sum(self._dx_seed) / self.smoothing
        else:
            alpha = 1.0 / self.smoothing
            self._adx = alpha * dx + (1.0 - alpha) * self._adx
        return _DmiValue(plus_di=plus_di, minus_di=minus_di, adx=self._adx)

    def _set_previous(self, high: float, low: float, close: float) -> None:
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self.__init__(self.length, self.smoothing)


class AdxMacdConfluenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric FMZ ADX/MACD inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 10
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_price: PositiveFloat = 100.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 40


class AdxMacdConfluence(Strategy):
    """Follow agreement between DMI direction and MACD line direction.

    The source computes ADX but does not apply an ADX threshold. Its trade
    state persists through bars without full DMI/MACD agreement and reverses
    as soon as the opposite agreement appears.
    """

    def __init__(self, config: AdxMacdConfluenceConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")
        required_bars = max(
            config.adx_length + config.adx_smoothing,
            config.macd_slow + config.macd_signal,
        )
        required = config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

        self.instrument: Instrument | None = None
        self._dmi = _Dmi(config.adx_length, config.adx_smoothing)
        self._fast_ema = _Ema(config.macd_fast)
        self._slow_ema = _Ema(config.macd_slow)
        self._signal_ema = _Ema(config.macd_signal)
        self._trade = 0
        self._previous_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, execute=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, execute=True)

    def _process_bar(self, bar: Bar, *, execute: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._previous_close
        self._previous_close = close

        dmi = self._dmi.update(high, low, close)
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)
        if fast is None or slow is None:
            return
        macd_line = fast - slow
        signal_line = self._signal_ema.update(macd_line)
        if dmi is None or signal_line is None:
            return

        self._trade = trade_state(
            self._trade,
            dmi.plus_di,
            dmi.minus_di,
            macd_line,
            signal_line,
        )
        if not execute or self._trade == 0 or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if previous_close is not None and stop_triggered(
            trade=self._trade,
            close=close,
            previous_close=previous_close,
            stop_loss_price=float(self.config.stop_loss_price),
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._trade == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif self._trade == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx_macd_confluence", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_macd_confluence", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._dmi.reset()
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._signal_ema.reset()
        self._trade = 0
        self._previous_close = None
