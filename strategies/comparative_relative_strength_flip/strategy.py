from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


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


class ComparativeRelativeStrengthFlipConfig(StrategyConfig, frozen=True):
    trade_instrument_id: InstrumentId
    trade_bar_type: BarType
    index_instrument_id: InstrumentId
    index_bar_type: BarType
    crs_length: PositiveInt = 10
    crs_buy_band: PositiveFloat = 0.9988
    crs_sell_band: PositiveFloat = 0.9960
    crs_close_band: PositiveFloat = 0.9975
    trade_reverse: bool = False
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class ComparativeRelativeStrengthFlip(Strategy):
    """Comparative relative strength band flip on trade vs benchmark.

    FMZ index 4807 (比较相对强度策略Comparative-Relative-Strength-Strategy.md).
    ``nRes = sma(trade_close / index_close, len)``; long above buy band, short below
    sell band, flat when ratio crosses close band from prior stance. Dual-instrument
    lock (trade + index legs). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: ComparativeRelativeStrengthFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.trade_instrument: Instrument | None = None
        self._ratio_history: deque[float] = deque(maxlen=int(config.crs_length))
        self._pos = 0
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

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        if self._latest_index_close is None or self._latest_index_close <= 0.0:
            return None
        ratio = close / self._latest_index_close
        self._ratio_history.append(ratio)
        crs_len = int(self.config.crs_length)
        if len(self._ratio_history) < crs_len:
            return None
        n_res = sum(self._ratio_history) / crs_len
        self._pos = crs_state(
            n_res,
            buy_band=float(self.config.crs_buy_band),
            sell_band=float(self.config.crs_sell_band),
            close_band=float(self.config.crs_close_band),
            previous=self._pos,
        )
        possig = self._pos
        if self.config.trade_reverse:
            if possig == 1:
                possig = -1
            elif possig == -1:
                possig = 1

        if not trade or self._has_pending():
            return possig

        trade_id = self.config.trade_instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if possig == 1 and not is_long:
            if is_short:
                self.close_all_positions(trade_id)
            self._enter(OrderSide.BUY, close)
        elif possig == -1 and not is_short:
            if is_long:
                self.close_all_positions(trade_id)
            self._enter(OrderSide.SELL, close)
        elif possig == 0 and (is_long or is_short):
            self.close_all_positions(trade_id)
        return possig

    def _has_pending(self) -> bool:
        trade_id = self.config.trade_instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.trade_instrument is not None
        account = self.cache.account_for_venue(self.config.trade_instrument_id.venue)
        balance = account.balance_total(self.trade_instrument.get_settlement_currency()) if account else None
        if balance is None:
            return
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.trade_instrument.multiplier)
        )
        try:
            qty = self.trade_instrument.make_qty(raw, True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.trade_instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def on_stop(self) -> None:
        for instrument_id in (self.config.trade_instrument_id, self.config.index_instrument_id):
            self.cancel_all_orders(instrument_id)
        self.close_all_positions(self.config.trade_instrument_id)
        self.unsubscribe_bars(self.config.trade_bar_type)
        self.unsubscribe_bars(self.config.index_bar_type)

    def on_reset(self) -> None:
        self._ratio_history.clear()
        self._pos = 0
        self._latest_index_close = None
