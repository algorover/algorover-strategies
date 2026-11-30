from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _CustomRsi:
    """Pine custom RSI: rma of gains/losses with len=2."""

    def __init__(self, length: int) -> None:
        self._up = _WilderRma(length)
        self._down = _WilderRma(length)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is not None:
            change = close - self._prev
            up = self._up.update(max(change, 0.0))
            down = self._down.update(-min(change, 0.0))
            if up is not None and down is not None:
                if down == 0.0:
                    self.value = 100.0
                elif up == 0.0:
                    self.value = 0.0
                else:
                    self.value = 100.0 - 100.0 / (1.0 + up / down)
        self._prev = close
        return self.value

    def reset(self) -> None:
        self._up.reset()
        self._down.reset()
        self._prev = None
        self.value = None


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class RmaRsiCrossPctBracketLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    rsi_lower: PositiveFloat = 14.0
    rsi_upper: PositiveFloat = 86.0
    pyramiding_less_than: PositiveInt = 2
    pyramiding_equal_to: PositiveInt = 1
    pyramiding_greater_than: PositiveInt = 1_000_000
    take_profit_pct: PositiveFloat = 0.0033
    stop_loss_pct: PositiveFloat = 0.0055
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class RmaRsiCrossPctBracketLong(Strategy):
    """Custom RMA-RSI crossunder long with percent TP/SL brackets.

    FMZ index 5423 (趋势跟踪移动止损均线策略Trend-Following-Moving-Stop-Loss-MA-Strategy.md).
    Executable Pine: ``longs only``; entry on ``crossunder(rsi, 14)`` with custom len=2 RSI;
    pyramiding counter; TP 0.33% / SL 0.55% from average entry (trailing stop default off).
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    2026-08-21: do not reset position state inside ``_advance`` on TP/SL so ``on_bar`` can close.
    """

    def __init__(self, config: RmaRsiCrossPctBracketLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _CustomRsi(int(config.rsi_length))
        self._prev_rsi: float | None = None
        self._section_longs = 0
        self._section_long_conditions = 0
        self._total_longs = 0.0
        self._average_longs = 0.0
        self._last_long_time = 0
        self._last_short_time = 0
        self._in_long = False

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
        long_signal, long_close = signals
        close = bar.close.as_double()
        if long_close and self._in_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_position_state()
            return
        if long_signal:
            self._enter_long(close, bar.ts_event)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_rsi = self._prev_rsi
        rsi_val = self._rsi.update(close)
        if rsi_val is None or prev_rsi is None:
            if rsi_val is not None:
                self._prev_rsi = rsi_val
            return None
        long_logic = _crossed_under(prev_rsi, float(self.config.rsi_lower), rsi_val, float(self.config.rsi_lower))
        if long_logic:
            self._section_longs += 1
        long_condition = long_logic and (
            self._section_longs <= int(self.config.pyramiding_less_than)
            or self._section_longs >= int(self.config.pyramiding_greater_than)
            or self._section_longs == int(self.config.pyramiding_equal_to)
        )
        if long_condition:
            self._section_long_conditions += 1
            self._total_longs += close
            self._average_longs = self._total_longs / self._section_long_conditions
            self._last_long_time = bar.ts_event
            self._in_long = True
        long_close = False
        if self._in_long and self._average_longs > 0.0 and not long_condition:
            tp = self._average_longs * (1.0 + float(self.config.take_profit_pct))
            sl = self._average_longs * (1.0 - float(self.config.stop_loss_pct))
            long_close = close > tp or close < sl
        self._prev_rsi = rsi_val
        if not trade:
            return None
        return long_condition, long_close

    def _enter_long(self, price: float, ts_event: int) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._last_long_time = ts_event
        self._in_long = True

    def _reset_position_state(self) -> None:
        self._section_longs = 0
        self._section_long_conditions = 0
        self._total_longs = 0.0
        self._average_longs = 0.0
        self._in_long = False

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None or price <= 0.0:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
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
        self._rsi.reset()
        self._prev_rsi = None
        self._reset_position_state()
        self._last_long_time = 0
        self._last_short_time = 0
