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


class AdxFilteredChandeKrollStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    p_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 1.0
    stop_lookback: PositiveInt = 9
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 30


class _Rma:
    """Pine-compatible Wilder moving average with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class AdxFilteredChandeKrollStop(Strategy):
    """Chande-Kroll crossings filtered by a Pine-compatible ADX calculation.

    The FMZ source intentionally maps a close cross below ``stop_long`` to a
    long entry and a cross above ``stop_short`` to a short entry. The unusual
    direction is retained exactly. The plotted stop lines are signal levels,
    not protective exit orders, and opposite entries reverse the position.
    """

    def __init__(self, config: AdxFilteredChandeKrollStopConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.p_period))
        self._lows: deque[float] = deque(maxlen=int(config.p_period))
        self._first_high_stops: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._first_low_stops: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._atr = _Rma(int(config.p_period))
        self._tr = _Rma(int(config.di_length))
        self._plus_dm = _Rma(int(config.di_length))
        self._minus_dm = _Rma(int(config.di_length))
        self._adx = _Rma(int(config.adx_smoothing))
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._previous_stop_long: float | None = None
        self._previous_stop_short: float | None = None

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
        long_signal, short_signal = self._advance(bar, trade=True)
        if self._has_pending() or (not long_signal and not short_signal):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        true_range = self._true_range(high, low, self._previous_close)
        atr = self._atr.update(true_range)

        self._highs.append(high)
        self._lows.append(low)
        p_ready = len(self._highs) == int(self.config.p_period) and atr is not None
        if p_ready:
            self._first_high_stops.append(
                max(self._highs) - float(self.config.atr_multiplier) * atr,
            )
            self._first_low_stops.append(
                min(self._lows) + float(self.config.atr_multiplier) * atr,
            )

        stop_short = None
        stop_long = None
        if len(self._first_high_stops) == int(self.config.stop_lookback):
            stop_short = max(self._first_high_stops)
            stop_long = min(self._first_low_stops)

        adx = self._update_adx(high, low, true_range)
        long_signal = False
        short_signal = False
        if (
            trade
            and adx is not None
            and adx > float(self.config.adx_threshold)
            and self._previous_close is not None
        ):
            if stop_long is not None and self._previous_stop_long is not None:
                long_signal = self._previous_close >= self._previous_stop_long and close < stop_long
            if stop_short is not None and self._previous_stop_short is not None:
                short_signal = self._previous_close <= self._previous_stop_short and close > stop_short

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        self._previous_stop_long = stop_long
        self._previous_stop_short = stop_short
        return long_signal, short_signal

    def _update_adx(self, high: float, low: float, true_range: float) -> float | None:
        plus_dm = None
        minus_dm = None
        if self._previous_high is not None and self._previous_low is not None:
            up = high - self._previous_high
            down = self._previous_low - low
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

        tr_value = self._tr.update(true_range)
        plus_value = self._plus_dm.update(plus_dm)
        minus_value = self._minus_dm.update(minus_dm)
        if tr_value is None or plus_value is None or minus_value is None:
            return self._adx.value
        plus = 0.0 if tr_value == 0.0 else 100.0 * plus_value / tr_value
        minus = 0.0 if tr_value == 0.0 else 100.0 * minus_value / tr_value
        total = plus + minus
        dx = 100.0 * abs(plus - minus) / (1.0 if total == 0.0 else total)
        return self._adx.update(dx)

    @staticmethod
    def _true_range(high: float, low: float, previous_close: float | None) -> float:
        if previous_close is None:
            return high - low
        return max(high - low, abs(high - previous_close), abs(low - previous_close))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug="adx_filtered_chande_kroll_stop", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_filtered_chande_kroll_stop", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * float(self.config.order_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._first_high_stops.clear()
        self._first_low_stops.clear()
        self._atr.reset()
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._previous_stop_long = None
        self._previous_stop_short = None
