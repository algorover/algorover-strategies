from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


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


class _Hl2SuperTrendDir:
    """Classic hl2 SuperTrend with buy/sell flip signals (FMZ 5331)."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.long_stop: float | None = None
        self.short_stop: float | None = None
        self.direction = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[bool, bool]:
        hl2 = (high + low) / 2.0
        band_atr = self.multiplier * atr
        raw_long = hl2 - band_atr
        raw_short = hl2 + band_atr
        if self.long_stop is None or self.short_stop is None:
            long_prev, short_prev, prior_dir = raw_long, raw_short, self.direction
            self.long_stop, self.short_stop = raw_long, raw_short
        else:
            long_prev, short_prev, prior_dir = self.long_stop, self.short_stop, self.direction
            prev_close = self.prev_close if self.prev_close is not None else close
            self.long_stop = max(raw_long, long_prev) if prev_close > long_prev else raw_long
            self.short_stop = min(raw_short, short_prev) if prev_close < short_prev else raw_short
        if prior_dir == -1 and close > short_prev:
            self.direction = 1
        elif prior_dir == 1 and close < long_prev:
            self.direction = -1
        self.prev_close = close
        return prior_dir == -1 and self.direction == 1, prior_dir == 1 and self.direction == -1

    def reset(self) -> None:
        self.long_stop = self.short_stop = self.prev_close = None
        self.direction = 1


class SupertrendAtrRiskBracketFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_atr_period: PositiveInt = 10
    st_atr_multiplier: PositiveFloat = 3.0
    stop_atr_period: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 1.5
    risk_reward: PositiveFloat = 1.0
    risk_per_trade_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class SupertrendAtrRiskBracketFlip(Strategy):
    """SuperTrend flip with ATR risk-sized entries and bracket exits.

    FMZ index 5331 (Supertrend-ATR-Strategy.md). hl2 SuperTrend flips open
    long/short; position size follows Pine
    ``floor(equity * risk_pct / stop_distance)``; stop/target from ATR(14)
    with multiplier 1.5 and risk-reward 1.0. Brackets checked on bar high/low.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: SupertrendAtrRiskBracketFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._st_atr = _WilderAtr(int(config.st_atr_period))
        self._stop_atr = _WilderAtr(int(config.stop_atr_period))
        self._supertrend = _Hl2SuperTrendDir(float(config.st_atr_multiplier))
        self._stop_price = 0.0
        self._target_price = 0.0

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long and self._stop_price > 0.0 and (
            low <= self._stop_price or high >= self._target_price
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_brackets()
            is_long = False
        elif is_short and self._stop_price > 0.0 and (
            high >= self._stop_price or low <= self._target_price
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_brackets()
            is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal, stop_atr = signals
        close = bar.close.as_double()
        if buy_signal and stop_atr is not None:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            stop = close - stop_atr * float(self.config.stop_atr_multiplier)
            distance = close - stop
            if distance <= 0.0:
                return
            target = close + distance * float(self.config.risk_reward)
            self._stop_price = stop
            self._target_price = target
            self._enter(OrderSide.BUY, stop_distance=distance)
        elif sell_signal and stop_atr is not None:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            stop = close + stop_atr * float(self.config.stop_atr_multiplier)
            distance = stop - close
            if distance <= 0.0:
                return
            target = close - distance * float(self.config.risk_reward)
            self._stop_price = stop
            self._target_price = target
            self._enter(OrderSide.SELL, stop_distance=distance)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        st_atr = self._st_atr.update(high, low, close)
        stop_atr = self._stop_atr.update(high, low, close)
        if st_atr is None:
            return None
        buy_signal, sell_signal = self._supertrend.update(high, low, close, st_atr)
        if not trade:
            return None
        return buy_signal, sell_signal, stop_atr

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._target_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, *, stop_distance: float) -> None:
        quantity = self._qty(stop_distance)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, stop_distance: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None or stop_distance <= 0.0:
            return None
        equity = balance.as_double()
        raw = floor(
            (equity * float(self.config.risk_per_trade_pct) / 100.0) / stop_distance
        )
        if raw <= 0.0:
            return None
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._st_atr.reset()
        self._stop_atr.reset()
        self._supertrend.reset()
        self._reset_brackets()
