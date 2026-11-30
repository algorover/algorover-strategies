from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    if not highs or len(highs) != len(lows):
        return None
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def crs_state(
    ratio: float,
    *,
    buy_band: float,
    sell_band: float,
    close_band: float,
    previous: int,
) -> int:
    if ratio > buy_band:
        return 1
    if ratio < sell_band:
        return -1
    if previous == 1 and ratio < close_band:
        return 0
    if previous == -1 and ratio > close_band:
        return 0
    return previous


class Combo123ReversalCrsConfig(StrategyConfig, frozen=True):
    trade_instrument_id: InstrumentId
    trade_bar_type: BarType
    index_instrument_id: InstrumentId
    index_bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    crs_length: PositiveInt = 10
    crs_buy_band: PositiveFloat = 0.9988
    crs_sell_band: PositiveFloat = 0.9960
    crs_close_band: PositiveFloat = 0.9975
    trade_reverse: bool = False
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class Combo123ReversalCrs(Strategy):
    """123 Reversal plus comparative relative strength combo stance.

    FMZ index 3655 (Quantitative-Strategy-Based-on-Reversal-and-Comparative-Relative-Strength.md).
    Long when Reversal123 and CRS both +1; short when both -1; else ``close_all``.
    CRS: ``sma(trade_close/index_close, len)`` vs buy/sell/close bands. Dual
    instrument lock (trade + index legs). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL`` on both legs.

    Changelog 2026-08-17: initial port; dual-instrument CRS ratio on same TF.
    """

    def __init__(self, config: Combo123ReversalCrsConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.trade_instrument: Instrument | None = None
        history = max(int(config.stochastic_period), int(config.crs_length), 3) + 2
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._trade_closes: deque[float] = deque(maxlen=history)
        self._index_closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._ratio_history: deque[float] = deque(maxlen=int(config.crs_length))
        self._reversal_pos = 0
        self._crs_pos = 0
        self._desired = 0
        self._latest_index_close: float | None = None

    def on_start(self) -> None:
        self.trade_instrument = self.cache.instrument(self.config.trade_instrument_id)
        if self.trade_instrument is None:
            self.log.error(f"Trade instrument unavailable: {self.config.trade_instrument_id}")
            self.stop()
            return
        if self.cache.instrument(self.config.index_instrument_id) is None:
            self.log.error(f"Index instrument unavailable: {self.config.index_instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.trade_bar_type, start, callback=None)
        self.request_bars(self.config.index_bar_type, start, callback=None)
        self.subscribe_bars(self.config.trade_bar_type)
        self.subscribe_bars(self.config.index_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.config.index_bar_type:
                self._latest_index_close = data.close.as_double()
            if data.bar_type == self.config.trade_bar_type:
                self._advance(data, trade=False)

    # Cython exposes the Actor callback without its source-level Bar annotation.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.index_bar_type:
            self._latest_index_close = bar.close.as_double()
        if bar.bar_type != self.config.trade_bar_type or self.trade_instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._trade_closes.append(close)

        if len(self._trade_closes) < 3:
            return

        stoch_period = int(self.config.stochastic_period)
        if len(self._highs) >= stoch_period:
            highs_window = tuple(list(self._highs)[-stoch_period:])
            lows_window = tuple(list(self._lows)[-stoch_period:])
            raw = stochastic_value(close, highs_window, lows_window)
            if raw is not None:
                self._raw_stoch.append(raw)
            if self._raw_stoch:
                fast = sum(self._raw_stoch) / len(self._raw_stoch)
                self._fast_stoch.append(fast)
            d_period = int(self.config.stochastic_d_period)
            if len(self._fast_stoch) >= d_period:
                slow = sum(self._fast_stoch) / len(self._fast_stoch)
                fast_val = self._fast_stoch[-1]
                closes3 = (self._trade_closes[-3], self._trade_closes[-2], self._trade_closes[-1])
                self._reversal_pos = reversal123_state(
                    closes3,
                    fast=fast_val,
                    slow=slow,
                    level=float(self.config.stochastic_level),
                    previous=self._reversal_pos,
                )

        if self._latest_index_close is not None and self._latest_index_close > 0.0:
            ratio = close / self._latest_index_close
            self._ratio_history.append(ratio)
            crs_len = int(self.config.crs_length)
            if len(self._ratio_history) >= crs_len:
                n_res = sum(self._ratio_history) / crs_len
                self._crs_pos = crs_state(
                    n_res,
                    buy_band=float(self.config.crs_buy_band),
                    sell_band=float(self.config.crs_sell_band),
                    close_band=float(self.config.crs_close_band),
                    previous=self._crs_pos,
                )

        if self._reversal_pos == 1 and self._crs_pos == 1:
            pos = 1
        elif self._reversal_pos == -1 and self._crs_pos == -1:
            pos = -1
        else:
            pos = 0

        if self.config.trade_reverse:
            if pos == 1:
                pos = -1
            elif pos == -1:
                pos = 1

        if pos == self._desired:
            return
        self._desired = pos
        if not trade or self._has_pending():
            return
        self._rebalance(pos, close)

    def _rebalance(self, desired: int, close: float) -> None:
        trade_id = self.config.trade_instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if desired == 1:
            if is_short:
                self.close_all_positions(trade_id)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif desired == -1:
            if is_long:
                self.close_all_positions(trade_id)
            if not is_short:
                self._enter(OrderSide.SELL, close)
        else:
            if is_long or is_short:
                self.close_all_positions(trade_id)

    def _has_pending(self) -> bool:
        trade_id = self.config.trade_instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.trade_instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.trade_instrument is not None
        account = self.cache.account_for_venue(self.config.trade_instrument_id.venue)
        balance = account.balance_total(self.trade_instrument.get_settlement_currency()) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.trade_instrument.multiplier)
        )
        try:
            return self.trade_instrument.make_qty(raw, True)
        except ValueError:
            return None

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._trade_closes.clear()
        self._index_closes.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._ratio_history.clear()
        self._reversal_pos = 0
        self._crs_pos = 0
        self._desired = 0
        self._latest_index_close = None
