from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _HeikinAshi:
    def __init__(self) -> None:
        self._ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self.ha_high: float | None = None
        self.ha_low: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> None:
        ha_close = (open_ + high + low + close) / 4.0
        if self._ha_open is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._ha_open + (self._prev_ha_close or ha_close)) / 2.0
        self._ha_open = ha_open
        self._prev_ha_close = ha_close
        self.ha_high = max(high, ha_open, ha_close)
        self.ha_low = min(low, ha_open, ha_close)

    def reset(self) -> None:
        self._ha_open = None
        self._prev_ha_close = None
        self.ha_high = None
        self.ha_low = None


def _donchian_mid(highs: deque[float], lows: deque[float], period: int) -> float | None:
    if len(highs) < period or len(lows) < period:
        return None
    window_h = list(highs)[-period:]
    window_l = list(lows)[-period:]
    return (max(window_h) + min(window_l)) / 2.0


class HaIchimokuTrendFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 24
    senkou_b_period: PositiveInt = 51
    displacement: PositiveInt = 24
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class HaIchimokuTrendFlip(Strategy):
    """Heikin-Ashi momentum with Ichimoku cloud filter and close-only exits.

    FMZ index 4846 (Heiken-Ashi-and-Ichimoku-Kinko-Hyo-Trading-Strategy.md).
    Long when HA high exceeds prior two HA highs, close above chikou and cloud top,
    and TK alignment; short symmetric on HA low. ``strategy.close`` legs for
    weakening conditions; ``strategy.entry`` flips direction. Ichimoku uses regular
    close/high/low (not HA). Displacement 24 for cloud/chikou indexing per Pine.
    Heikin Ashi from bar OHLC. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: HaIchimokuTrendFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ha = _HeikinAshi()
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self._closes: deque[float] = deque()
        self._span_a_history: deque[float] = deque()
        self._span_b_history: deque[float] = deque()
        self._ha_high_history: deque[float] = deque(maxlen=3)
        self._ha_low_history: deque[float] = deque(maxlen=3)
        self._history_cap = max(
            int(config.senkou_b_period),
            int(config.kijun_period),
            int(config.tenkan_period),
        ) + int(config.displacement) + 2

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()

        if signals["long_entry"]:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not self.portfolio.is_net_long(trade_id):
                self._enter(OrderSide.BUY, close)
        if signals["short_entry"]:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not self.portfolio.is_net_short(trade_id):
                self._enter(OrderSide.SELL, close)
        if signals["close_long"] and self.portfolio.is_net_long(trade_id):
            self.close_all_positions(trade_id, reduce_only=True)
        if signals["close_short"] and self.portfolio.is_net_short(trade_id):
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._ha.update(o, h, l, c)
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        while len(self._highs) > self._history_cap:
            self._highs.popleft()
            self._lows.popleft()
            self._closes.popleft()

        tenkan = _donchian_mid(self._highs, self._lows, int(self.config.tenkan_period))
        kijun = _donchian_mid(self._highs, self._lows, int(self.config.kijun_period))
        span_b = _donchian_mid(self._highs, self._lows, int(self.config.senkou_b_period))
        if tenkan is None or kijun is None or span_b is None:
            return None

        span_a = (tenkan + kijun) / 2.0
        self._span_a_history.append(span_a)
        self._span_b_history.append(span_b)
        while len(self._span_a_history) > self._history_cap:
            self._span_a_history.popleft()
            self._span_b_history.popleft()

        disp = int(self.config.displacement)
        if len(self._span_a_history) < disp or len(self._closes) < disp:
            return None
        span_a_cloud = self._span_a_history[-disp]
        span_b_cloud = self._span_b_history[-disp]
        senkou_h = max(span_a_cloud, span_b_cloud)
        senkou_l = min(span_a_cloud, span_b_cloud)
        chikou = self._closes[-disp]

        if self._ha.ha_high is not None and self._ha.ha_low is not None:
            self._ha_high_history.append(self._ha.ha_high)
            self._ha_low_history.append(self._ha.ha_low)

        if not trade or len(self._ha_high_history) < 3 or len(self._ha_low_history) < 3:
            return None

        ha_highs = list(self._ha_high_history)
        ha_lows = list(self._ha_low_history)
        long_entry = (
            ha_highs[-1] > max(ha_highs[-2], ha_highs[-3])
            and c > chikou
            and c > senkou_h
            and (tenkan >= kijun or c > kijun)
        )
        short_entry = (
            ha_lows[-1] < min(ha_lows[-2], ha_lows[-3])
            and c < chikou
            and c < senkou_l
            and (tenkan <= kijun or c < kijun)
        )
        close_long = (
            ha_lows[-1] < min(ha_lows[-2], ha_lows[-3])
            and (tenkan < kijun or c < tenkan or c < kijun or c < senkou_h or c < chikou)
        )
        close_short = (
            ha_highs[-1] > max(ha_highs[-2], ha_highs[-3])
            and (tenkan > kijun or c > tenkan or c > kijun or c > senkou_l or c > chikou)
        )
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "close_long": close_long,
            "close_short": close_short,
        }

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
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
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
        self._ha.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._span_a_history.clear()
        self._span_b_history.clear()
        self._ha_high_history.clear()
        self._ha_low_history.clear()
