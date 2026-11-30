from __future__ import annotations

import math
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MacdSignalEmaMartingalePyramidConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 8
    slow_ema_length: PositiveInt = 49
    signal_fast_length: PositiveInt = 300
    signal_slow_length: PositiveInt = 600
    step_add_pct: PositiveFloat = 2.5
    max_add_legs: PositiveInt = 6
    long_take_profit_pct: PositiveFloat = 0.01
    short_take_profit_pct: PositiveFloat = 0.01
    martingale: PositiveFloat = 1.6
    leg_notional_fraction: PositiveFloat = 0.10
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class MacdSignalEmaMartingalePyramid(Strategy):
    """MACD-line dual EMA cross with martingale pyramid adds and percent take-profit.

    FMZ index 5470 (Cross-Pair-Bollinger-Band-Crossover-Quantitative-Strategy.md).
    Executable Pine uses ``macd = ema(8)-ema(49)`` and crosses of ``ema(macd,300)`` vs
    ``ema(macd,600)``; pyramid limit adds on drawdown steps with ``martingale^y`` sizing;
    flat at ``avg * (1 ± tp%)``. Title mentions Bollinger bands but code is MACD-only.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Limit adds become market triggers
    when price reaches the step level.
    """

    def __init__(self, config: MacdSignalEmaMartingalePyramidConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._sig_fast = ExponentialMovingAverage(int(config.signal_fast_length))
        self._sig_slow = ExponentialMovingAverage(int(config.signal_slow_length))
        self._prev_sig_fast: float | None = None
        self._prev_sig_slow: float | None = None
        self._first_entry_price = 0.0
        self._open_legs = 0
        self._last_add_trigger = 0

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

        if is_long:
            avg = self._avg_price()
            if avg is not None:
                tp = avg * (1.0 + float(self.config.long_take_profit_pct))
                if high >= tp:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._reset_cycle()
                    is_long = False
        elif is_short:
            avg = self._avg_price()
            if avg is not None:
                tp = avg * (1.0 - float(self.config.short_take_profit_pct))
                if low <= tp:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._reset_cycle()
                    is_short = False

        entry_long, entry_short = self._advance(bar, trade=True)
        if self._has_pending():
            return

        if entry_long and self.config.allow_long and not is_long and not is_short:
            self._open_leg(OrderSide.BUY, close, leg_index=0)
            self._first_entry_price = close
            self._open_legs = 1
            self._last_add_trigger = 0
        elif entry_short and self.config.allow_short and not is_long and not is_short:
            self._open_leg(OrderSide.SELL, close, leg_index=0)
            self._first_entry_price = close
            self._open_legs = 1
            self._last_add_trigger = 0

        if is_long and self._open_legs <= int(self.config.max_add_legs):
            y = self._open_legs + 1
            step = self._first_entry_price * (
                1.0 - float(self.config.step_add_pct) * y / 100.0
            )
            if low <= step and y > self._last_add_trigger:
                self._open_leg(OrderSide.BUY, close, leg_index=self._open_legs)
                self._open_legs += 1
                self._last_add_trigger = y
        elif is_short and self._open_legs <= int(self.config.max_add_legs):
            y = self._open_legs + 1
            step = self._first_entry_price * (
                1.0 + float(self.config.step_add_pct) * y / 100.0
            )
            if high >= step and y > self._last_add_trigger:
                self._open_leg(OrderSide.SELL, close, leg_index=self._open_legs)
                self._open_legs += 1
                self._last_add_trigger = y

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        entry_long = entry_short = False
        if not self._fast.initialized or not self._slow.initialized:
            return entry_long, entry_short

        macd = float(self._fast.value) - float(self._slow.value)
        self._sig_fast.update_raw(macd)
        self._sig_slow.update_raw(macd)
        if not self._sig_fast.initialized or not self._sig_slow.initialized:
            return entry_long, entry_short

        sig_f = float(self._sig_fast.value)
        sig_s = float(self._sig_slow.value)
        if trade and self._prev_sig_fast is not None and self._prev_sig_slow is not None:
            entry_long = _crossed_over(self._prev_sig_fast, self._prev_sig_slow, sig_f, sig_s)
            entry_short = _crossed_under(self._prev_sig_fast, self._prev_sig_slow, sig_f, sig_s)
        self._prev_sig_fast = sig_f
        self._prev_sig_slow = sig_s
        return entry_long, entry_short

    def _avg_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        pos = positions[0]
        return float(pos.avg_px_open)

    def _open_leg(self, side: OrderSide, close: float, *, leg_index: int) -> None:
        scale = math.pow(float(self.config.martingale), leg_index)
        fraction = float(self.config.leg_notional_fraction) * scale
        quantity = self._qty(close, fraction)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _reset_cycle(self) -> None:
        self._first_entry_price = 0.0
        self._open_legs = 0
        self._last_add_trigger = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, fraction: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * fraction / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._sig_fast.reset()
        self._sig_slow.reset()
        self._prev_sig_fast = None
        self._prev_sig_slow = None
        self._reset_cycle()
