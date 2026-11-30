from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Any, Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5


def _average_open_price(positions: Sequence[Any], fallback: float) -> float:
    """Return a Position's average price, never the portfolio net quantity."""
    return float(positions[0].avg_px_open) if positions else fallback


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


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start

        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MultiOrderBbSarAtrBreakoutLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    risk_per_trade_pct: PositiveFloat = 1.0
    bb_length: PositiveInt = 60
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    max_layers: PositiveInt = 5
    atr_length: PositiveInt = 42
    atr_ma_length: PositiveInt = 300
    ema_length: PositiveInt = 300
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    warmup_days: PositiveInt = 120


class MultiOrderBbSarAtrBreakoutLong(Strategy):
    """BB upper breakout with SAR/EMA/ATR filters and layered long entries.

    FMZ index 4331 (Multi-Order-Breakout-Trend-Following-Strategy.md). Long when
  close exceeds upper Bollinger, SAR, and EMA while ATR exceeds its 100-bar SMA;
  pyramids up to five risk-sized layers. Exit all on middle-band or SAR crossunder;
  each layer carries a 2% stop from average entry. Source ``period: 3h`` (Binance
  unsupported) → ``1-HOUR-LAST-EXTERNAL``; BB/ATR/EMA lengths rescaled 3× for
  equivalent lookback.
    """

    def __init__(self, config: MultiOrderBbSarAtrBreakoutLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb_basis = SimpleMovingAverage(int(config.bb_length))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._atr_ma = SimpleMovingAverage(int(config.atr_ma_length))
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._prev_close: float | None = None
        self._prev_middle: float | None = None
        self._prev_sar: float | None = None
        self._layers = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            self.clock.utc_now() - timedelta(days=self.config.warmup_days),
            None,
            0,
            None,
            None,
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long:
            positions = self.cache.positions_open(
                instrument_id=trade_id,
                strategy_id=self.id,
            )
            avg_px = _average_open_price(positions, close)
            stop_px = avg_px * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if low <= stop_px:
                self.close_all_positions(trade_id)
                self._layers = 0
                is_long = False

        state = self._advance(bar, trade=True)
        if state is None:
            return

        long_entry, exit_all = state
        if exit_all and (is_long or self._layers > 0):
            self.close_all_positions(trade_id)
            self._layers = 0
            is_long = False

        if long_entry and self._layers < int(self.config.max_layers) and not self._has_pending():
            qty = self._risk_qty(close)
            if qty is not None:
                self.submit_order(
                    self.order_factory.market(
                        instrument_id=trade_id,
                        order_side=OrderSide.BUY,
                        quantity=qty,
                    ),
                )
                self._layers += 1

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._bb_basis.update_raw(close)
        self._ema.update_raw(close)
        self._closes.append(close)
        atr_val = self._atr.update(high, low, close)
        if atr_val is not None:
            self._atr_ma.update_raw(atr_val)
        sar_val = self._sar.update(high, low, close)

        if (
            not self._bb_basis.initialized
            or not self._ema.initialized
            or not self._atr_ma.initialized
            or atr_val is None
            or sar_val is None
        ):
            return None

        stdev = _pine_stdev(self._closes, int(self.config.bb_length))
        if stdev is None:
            return None

        middle = float(self._bb_basis.value)
        upper = middle + float(self.config.bb_mult) * stdev
        ema_val = float(self._ema.value)
        atr_ma = float(self._atr_ma.value)

        long_entry = False
        exit_all = False
        if trade:
            long_entry = (
                close > upper
                and close > sar_val
                and close > ema_val
                and atr_val > atr_ma
            )
            if self._prev_close is not None and self._prev_middle is not None:
                exit_all = (
                    _crossed_under(self._prev_close, self._prev_middle, close, middle)
                    or (
                        self._prev_sar is not None
                        and _crossed_under(self._prev_close, self._prev_sar, close, sar_val)
                    )
                )

        self._prev_close = close
        self._prev_middle = middle
        self._prev_sar = sar_val
        return long_entry, exit_all

    def _risk_qty(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.get_settlement_currency()) if account else None
        if balance is None or price <= 0.0:
            return None
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        if stop_frac <= 0.0:
            return None
        raw = balance.as_double() * (float(self.config.risk_per_trade_pct) / 100.0) / (
            price * stop_frac * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, True)
        except ValueError:
            return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_middle = None
        self._prev_sar = None
        self._layers = 0
