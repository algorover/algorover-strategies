from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class AoStochRsiAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ao_fast_length: PositiveInt = 5
    ao_slow_length: PositiveInt = 34
    stoch_k_length: PositiveInt = 14
    stoch_d_length: PositiveInt = 3
    stoch_oversold: PositiveFloat = 20.0
    stoch_overbought: PositiveFloat = 80.0
    rsi_length: PositiveInt = 10
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    atr_length: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AoStochRsiAtrBracketFlip(Strategy):
    """AO reversal with Stoch and RSI extremes plus ATR brackets at entry.

    FMZ index 3895 — Multi-Indicator-Buy-and-Sell-Strategy.md. Long when smoothed
    stochastic K is below 20, RSI below 30, and AO rises; short when K above 80,
    RSI above 70, and AO falls. Brackets anchor to the signal bar: long stop at
    ``low - ATR`` and target at ``close + ATR``; short is symmetric. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: AoStochRsiAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = max(int(config.ao_slow_length), int(config.stoch_k_length) + int(config.stoch_d_length)) + 5
        self._hl2_values: deque[float] = deque(maxlen=hist)
        self._ao_fast = _RollingSma(int(config.ao_fast_length))
        self._ao_slow = _RollingSma(int(config.ao_slow_length))
        self._highs: deque[float] = deque(maxlen=hist)
        self._lows: deque[float] = deque(maxlen=hist)
        self._closes: deque[float] = deque(maxlen=hist)
        self._raw_k: deque[float] = deque(maxlen=hist)
        self._k_sma = _RollingSma(int(config.stoch_d_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_ao: float | None = None
        self._last_atr: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        long_entry, short_entry = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._brackets_hit(high, low, is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            atr = self._last_atr or 0.0
            self._set_brackets(low - atr, close + atr, is_long=True)
            self._enter(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            atr = self._last_atr or 0.0
            self._set_brackets(high + atr, close - atr, is_long=False)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0
        self._hl2_values.append(hl2)
        fast = self._ao_fast.update(hl2)
        slow = self._ao_slow.update(hl2)
        ao = None if fast is None or slow is None else (fast - slow) * 1000.0

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        raw_k = self._raw_stoch_k()
        k_val = None if raw_k is None else self._k_sma.update(raw_k)
        self._rsi.update_raw(close)
        atr = self._update_atr(high, low, close)
        self._last_atr = atr

        if ao is None or k_val is None or not self._rsi.initialized or atr is None or self._prev_ao is None:
            if ao is not None:
                self._prev_ao = ao
            return None

        rsi_val = float(self._rsi.value) * 100.0
        long_entry = (
            k_val < float(self.config.stoch_oversold)
            and rsi_val < float(self.config.rsi_oversold)
            and ao > self._prev_ao
        )
        short_entry = (
            k_val > float(self.config.stoch_overbought)
            and rsi_val > float(self.config.rsi_overbought)
            and ao < self._prev_ao
        )
        self._prev_ao = ao
        if not trade:
            return None
        return long_entry, short_entry

    def _raw_stoch_k(self) -> float | None:
        length = int(self.config.stoch_k_length)
        if len(self._highs) < length or len(self._lows) < length or len(self._closes) < length:
            return None
        highs = list(self._highs)[-length:]
        lows = list(self._lows)[-length:]
        c = self._closes[-1]
        highest = max(highs)
        lowest = min(lows)
        if highest == lowest:
            return 50.0
        return 100.0 * (c - lowest) / (highest - lowest)

    def _update_atr(self, high: float, low: float, close: float) -> float | None:
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if prev_high is None or prev_low is None or prev_close is None:
            return None
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        self._atr_rma = _rma_step(self._atr_rma, tr, int(self.config.atr_length))
        return self._atr_rma

    def _set_brackets(self, stop: float, take_profit: float, *, is_long: bool) -> None:
        self._stop_price = stop
        self._take_profit_price = take_profit

    def _brackets_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug="ao_stoch_rsi_atr_bracket_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="ao_stoch_rsi_atr_bracket_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hl2_values.clear()
        self._ao_fast.reset()
        self._ao_slow.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_k.clear()
        self._k_sma.reset()
        self._rsi.reset()
        self._atr_rma = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_ao = None
        self._last_atr = None
        self._clear_brackets()
