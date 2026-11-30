from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class MtfDailyOpenKcExitConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tf_periods: tuple[int, ...] = (1, 10, 15, 30)
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 1.5
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class MtfDailyOpenKcExit(Strategy):
    """Multi-day open/close consensus entries with Keltner channel exits.

    FMZ index 3280 — Multi-Timeframe-Strategy.md. Executable Pine uses
    ``request.security`` on D/10D/15D/30D bars: all bullish (open<close) opens long,
    all bearish opens short. Exits via ``strategy.close`` when close crosses inside
    Keltner bands (long when close<upper, short when close>lower). Synthetic N-day
    windows approximate TV calendar multiples on ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: MtfDailyOpenKcExitConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_period = max(config.tf_periods)
        self._opens: deque[float] = deque(maxlen=max_period)
        self._closes: deque[float] = deque(maxlen=max_period)
        self._ranges: deque[float] = deque(maxlen=int(config.kc_length))
        self._prev_close: float | None = None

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
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        kc = self._keltner_before_append(high, low, close)
        if kc is not None and not self._has_pending():
            upper, lower = kc
            if is_long and close < upper:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            elif is_short and close > lower:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False

        self._append_bar(bar)
        if len(self._closes) < max(self.config.tf_periods) or self._has_pending():
            return

        bullish = all(self._tf_bullish(period) for period in self.config.tf_periods)
        bearish = all(not self._tf_bullish(period) for period in self.config.tf_periods)

        if bullish:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif bearish:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _tf_bullish(self, period: int) -> bool:
        opens = list(self._opens)
        closes = list(self._closes)
        if len(opens) < period:
            return False
        window_open = opens[-period]
        window_close = closes[-1]
        return window_open < window_close

    def _append_bar(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._opens.append(bar.open.as_double())
        self._closes.append(close)
        self._ranges.append(tr)
        self._prev_close = close

    def _keltner_before_append(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float, float] | None:
        klen = int(self.config.kc_length)
        if len(self._closes) < klen:
            return None
        closes = list(self._closes)
        ma = sum(closes[-klen:]) / klen
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        ranges = list(self._ranges)
        if len(ranges) < klen - 1:
            return None
        rangema = (sum(ranges) + tr) / klen
        mult = float(self.config.kc_mult)
        return ma + rangema * mult, ma - rangema * mult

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
        self._opens.clear()
        self._closes.clear()
        self._ranges.clear()
        self._prev_close = None
