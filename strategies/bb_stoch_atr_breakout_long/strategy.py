from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class BbStochAtrBreakoutLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stoch_length: PositiveInt = 14
    stoch_k_smooth: PositiveInt = 3
    stoch_d_smooth: PositiveInt = 3
    stoch_overbought: PositiveFloat = 80.0
    stoch_oversold: PositiveFloat = 20.0
    atr_length: PositiveInt = 14
    atr_threshold_mult: PositiveFloat = 1.5
    bracket_atr_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30


class BbStochAtrBreakoutLong(Strategy):
    """BB breach plus Stoch cross with ATR filter — long only with ATR bracket.

    FMZ index 4238 (Multi-Technical-Indicator-Smart-Volatility-Breakout-Strategy.md).
  Long when close below lower BB, Stoch K crosses above D in oversold, and ATR above
  its smoothed threshold; sell signal closes; entry ATR bracket stop/take at 1.5×ATR.
  Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
  Review 2026-08-18: Stoch %K SMA uses last ``k_smooth`` raw values (Pine ``ta.sma``).
  """

    def __init__(self, config: BbStochAtrBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb_basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._highs: deque[float] = deque(maxlen=int(config.stoch_length) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.stoch_length) + 2)
        self._stoch_closes: deque[float] = deque(maxlen=int(config.stoch_length) + 2)
        self._raw_k: deque[float] = deque(maxlen=int(config.stoch_k_smooth) + 2)
        self._d_window: deque[float] = deque(maxlen=int(config.stoch_d_smooth))
        self._atr = _WilderAtr(int(config.atr_length))
        self._atr_ma = SimpleMovingAverage(int(config.atr_length))
        self._prev_k = 0.0
        self._prev_d = 0.0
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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)

        if is_long:
            if self._bracket_hit(high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = False

        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return
        buy_sig, sell_sig = state
        close = bar.close.as_double()
        atr_val = self._atr.value

        if is_long and sell_sig:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long = False

        if buy_sig and not is_long and atr_val is not None:
            mult = float(self.config.bracket_atr_mult)
            stop_price = close - mult * atr_val
            take_profit_price = close + mult * atr_val
            if self._enter(close):
                self._stop_price = stop_price
                self._take_profit_price = take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._bb_basis.update_raw(close)
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._stoch_closes.append(close)
        atr_val = self._atr.update(high, low, close)
        if atr_val is not None:
            self._atr_ma.update_raw(atr_val)

        if not self._bb_basis.initialized or atr_val is None or not self._atr_ma.initialized:
            return None

        stdev = _pine_stdev(self._closes, int(self.config.bb_length))
        stoch_k, stoch_d = self._stoch_lines()
        if stdev is None or stoch_k is None or stoch_d is None:
            return None

        basis = float(self._bb_basis.value)
        dev = float(self.config.bb_mult) * stdev
        lower = basis - dev
        upper = basis + dev
        atr_threshold = float(self._atr_ma.value) * float(self.config.atr_threshold_mult)
        atr_ok = atr_val > atr_threshold

        buy_sig = sell_sig = False
        if trade and atr_ok:
            k_cross_up = _crossed_over(self._prev_k, self._prev_d, stoch_k, stoch_d)
            k_cross_down = _crossed_under(self._prev_k, self._prev_d, stoch_k, stoch_d)
            buy_sig = close < lower and k_cross_up and stoch_k < float(self.config.stoch_oversold)
            sell_sig = close > upper and k_cross_down and stoch_k > float(self.config.stoch_overbought)

        self._prev_k = stoch_k
        self._prev_d = stoch_d
        return buy_sig, sell_sig

    def _stoch_lines(self) -> tuple[float | None, float | None]:
        length = int(self.config.stoch_length)
        if len(self._stoch_closes) < length:
            return None, None
        h_window = list(self._highs)[-length:]
        l_window = list(self._lows)[-length:]
        hi = max(h_window)
        lo = min(l_window)
        if hi <= lo:
            raw_k = 50.0
        else:
            raw_k = 100.0 * (self._stoch_closes[-1] - lo) / (hi - lo)
        self._raw_k.append(raw_k)
        k_smooth = int(self.config.stoch_k_smooth)
        if len(self._raw_k) < k_smooth:
            return None, None
        stoch_k = sum(list(self._raw_k)[-k_smooth:]) / k_smooth
        d_smooth = int(self.config.stoch_d_smooth)
        self._d_window.append(stoch_k)
        if len(self._d_window) < d_smooth:
            return None, None
        stoch_d = sum(self._d_window) / len(self._d_window)
        return stoch_k, stoch_d

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        return True

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-stoch-atr-breakout-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-stoch-atr-breakout-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bb_basis.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._stoch_closes.clear()
        self._raw_k.clear()
        self._atr.reset()
        self._atr_ma.reset()
        self._prev_k = 0.0
        self._prev_d = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._d_window.clear()
