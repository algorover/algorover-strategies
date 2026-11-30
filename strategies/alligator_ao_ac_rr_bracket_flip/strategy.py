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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) == self.period:
            self.value = sum(self._values) / self.period
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _AwesomeOscillator:
    def __init__(self) -> None:
        self._short: deque[float] = deque(maxlen=5)
        self._long: deque[float] = deque(maxlen=34)
        self.value: float | None = None
        self._ao_hist: deque[float] = deque(maxlen=5)

    def update(self, high: float, low: float) -> float | None:
        midpoint = (high + low) / 2.0
        self._short.append(midpoint)
        self._long.append(midpoint)
        if len(self._long) < 34:
            return None
        short_ma = sum(self._short) / 5.0
        long_ma = sum(self._long) / 34.0
        self.value = short_ma - long_ma
        return self.value

    @property
    def ac(self) -> float | None:
        if self.value is None or len(self._ao_hist) < 5:
            return None
        ao_sma = sum(self._ao_hist) / 5.0
        return self.value - ao_sma

    def finalize_bar(self) -> None:
        if self.value is not None:
            self._ao_hist.append(self.value)

    def reset(self) -> None:
        self._short.clear()
        self._long.clear()
        self._ao_hist.clear()
        self.value = None


class AlligatorAoAcRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    jaw_length: PositiveInt = 13
    teeth_length: PositiveInt = 8
    lips_length: PositiveInt = 5
    jaw_offset: PositiveInt = 8
    teeth_offset: PositiveInt = 5
    lips_offset: PositiveInt = 3
    swing_lookback: PositiveInt = 5
    risk_reward_ratio: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AlligatorAoAcRrBracketFlip(Strategy):
    """Alligator lips/teeth cross with AO and AC confirmation and RR brackets.

    FMZ index 3901 (Multi-Indicator-Crossover-Momentum-Trend-Following-Strategy-with-Optimized-Take-Profit-and-Stop-Loss-System.md).
    Long on ``crossover(lips, teeth)`` with ``ao > 0`` and ``ac > 0``; short on mirrored
    crossunder with negative AO/AC. Stop at 5-bar low/high; take-profit at 2x risk distance.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AlligatorAoAcRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._jaw_sma = _PineSma(int(config.jaw_length))
        self._teeth_sma = _PineSma(int(config.teeth_length))
        self._lips_sma = _PineSma(int(config.lips_length))
        self._jaw_hist: deque[float] = deque(maxlen=int(config.jaw_offset) + 2)
        self._teeth_hist: deque[float] = deque(maxlen=int(config.teeth_offset) + 2)
        self._lips_hist: deque[float] = deque(maxlen=int(config.lips_offset) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._ao = _AwesomeOscillator()
        self._prev_lips: float | None = None
        self._prev_teeth: float | None = None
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if is_long and self._bracket_hit(long=True, high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False
            elif is_short and self._bracket_hit(long=False, high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            stop_level = min(self._lows) if self._lows else low
            self._enter(OrderSide.BUY, close)
            self._set_brackets(entry=close, stop=stop_level, long=True)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            stop_level = max(self._highs) if self._highs else high
            self._enter(OrderSide.SELL, close)
            self._set_brackets(entry=close, stop=stop_level, long=False)

    def _offset_value(self, hist: deque[float], offset: int) -> float | None:
        if len(hist) <= offset:
            return None
        return hist[-(offset + 1)]

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_lips = self._prev_lips
        prev_teeth = self._prev_teeth

        jaw_line = self._jaw_sma.update(close)
        teeth_line = self._teeth_sma.update(close)
        lips_line = self._lips_sma.update(close)
        if jaw_line is not None:
            self._jaw_hist.append(jaw_line)
        if teeth_line is not None:
            self._teeth_hist.append(teeth_line)
        if lips_line is not None:
            self._lips_hist.append(lips_line)

        self._lows.append(low)
        self._highs.append(high)
        self._ao.update(high, low)
        ao_val = self._ao.value
        self._ao.finalize_bar()
        ac_val = self._ao.ac

        lips = self._offset_value(self._lips_hist, int(self.config.lips_offset))
        teeth = self._offset_value(self._teeth_hist, int(self.config.teeth_offset))
        if lips is None or teeth is None or ao_val is None or ac_val is None:
            if lips is not None and teeth is not None:
                self._prev_lips = lips
                self._prev_teeth = teeth
            return None

        long_sig = short_sig = False
        if trade and prev_lips is not None and prev_teeth is not None:
            long_sig = (
                _crossed_over(prev_lips, prev_teeth, lips, teeth)
                and ao_val > 0.0
                and ac_val > 0.0
            )
            short_sig = (
                _crossed_under(prev_lips, prev_teeth, lips, teeth)
                and ao_val < 0.0
                and ac_val < 0.0
            )
        self._prev_lips = lips
        self._prev_teeth = teeth
        if not trade:
            return False, False
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, stop: float, long: bool) -> None:
        rr = float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = stop
            self._take_profit_price = entry + (entry - stop) * rr
        else:
            self._stop_price = stop
            self._take_profit_price = entry - (stop - entry) * rr

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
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
        if quantity is not None:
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
            emit_order_sizing_rejection(strategy_slug="alligator_ao_ac_rr_bracket_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="alligator_ao_ac_rr_bracket_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._jaw_sma.reset()
        self._teeth_sma.reset()
        self._lips_sma.reset()
        self._jaw_hist.clear()
        self._teeth_hist.clear()
        self._lips_hist.clear()
        self._lows.clear()
        self._highs.clear()
        self._ao.reset()
        self._prev_lips = None
        self._prev_teeth = None
        self._clear_brackets()
