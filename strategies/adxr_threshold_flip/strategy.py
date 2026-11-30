from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class _AdxTracker:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None

        assert self._prev_low is not None
        assert self._prev_close is not None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        tr_r = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if tr_r is None or plus_r is None or minus_r is None or tr_r == 0.0:
            return None

        plus_di = 100.0 * plus_r / tr_r
        minus_di = 100.0 * minus_r / tr_r
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx
            self.initialized = True
            return adx
        return None

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.adx = 0.0
        self.initialized = False


def adxr_state(
    adx_history: tuple[float, ...],
    *,
    adxr_lag: int,
    signal_low: float,
    signal_high: float,
    previous: int,
) -> int:
    if len(adx_history) <= adxr_lag:
        return previous
    current = adx_history[-1]
    lagged = adx_history[-1 - adxr_lag]
    adxr = (current + lagged) * 0.5
    if adxr < signal_low:
        return 1
    if adxr > signal_high:
        return -1
    return previous


class AdxrThresholdFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 11
    adxr_lag: PositiveInt = 11
    adxr_signal_low: PositiveFloat = 13.0
    adxr_signal_high: PositiveFloat = 45.0
    trade_reverse: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AdxrThresholdFlip(Strategy):
    """ADXR dual-threshold sticky long/short flip.

    FMZ index 5414 (Trend-Following-Dual-Moving-Average-Strategy.md). Executable
    Pine is HPotter ADXR only: ``pos`` long when ``xADXR < Signal1``, short when
    ``xADXR > Signal2``, else sticky; narrative dual-MA filter is not in Pine.
    Source ``period: 45m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance has no 45m);
    ``LengthADX``/``LengthADXR`` 14 rescaled ×45/60→11. Review 2026-08-21.
    """

    def __init__(self, config: AdxrThresholdFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._adx_values: deque[float] = deque(maxlen=int(config.adxr_lag) + 4)
        self._adx = _AdxTracker(int(config.adx_length))
        self._pos = 0
        self._desired = 0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        adx = self._adx.update(high, low, close)
        if adx is not None:
            self._adx_values.append(adx)
        if len(self._adx_values) <= self.config.adxr_lag:
            return None

        self._pos = adxr_state(
            tuple(self._adx_values),
            adxr_lag=int(self.config.adxr_lag),
            signal_low=float(self.config.adxr_signal_low),
            signal_high=float(self.config.adxr_signal_high),
            previous=self._pos,
        )
        possig = self._pos
        if self.config.trade_reverse and possig != 0:
            possig = -possig

        if possig == self._desired:
            return possig
        self._desired = possig
        if trade and not self._has_pending():
            self._rebalance(possig, close)
        return possig

    def _rebalance(self, desired: int, close: float) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if desired == 1:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif desired == -1:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def _qty(self, price: float):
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
            emit_order_sizing_rejection(strategy_slug="adxr_threshold_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="adxr_threshold_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._adx_values.clear()
        self._adx.reset()
        self._pos = 0
        self._desired = 0
