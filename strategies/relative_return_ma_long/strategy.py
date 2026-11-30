from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RelativeReturnMaLongConfig(StrategyConfig, frozen=True):
    trade_instrument_id: InstrumentId
    trade_bar_type: BarType
    index_instrument_id: InstrumentId
    index_bar_type: BarType
    loopback: PositiveInt = 40
    ma_length: PositiveInt = 10
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class RelativeReturnMaLong(Strategy):
    """Long-only when smoothed trade return exceeds index return.

    FMZ index 3513 (The-relative-momentum-strategy.md). Executable Pine with
    ``useStopAndIndexReturns`` and ``useStopAndIndexReturnsMa``: enter long when
    ``stock_return_ma > index_return_ma``, close when below. Trade leg uses chart
    ``close`` loopback on ``period: 15m``; index leg uses ``security(..., '1D',
    close)`` loopback. Default index ticker matches chart (BTC) but on daily bars.
    Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``; index →
    ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine 100% equity.

    Changelog 2026-08-14: initial port; dual-instrument index/trade legs.
    Changelog 2026-08-14 review: return pct denominator uses current close/index per Pine.
    """

    def __init__(self, config: RelativeReturnMaLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.trade_instrument: Instrument | None = None
        self._trade_closes: deque[float] = deque(maxlen=int(config.loopback) + 1)
        self._index_closes: deque[float] = deque(maxlen=int(config.loopback) + 1)
        self._stock_returns: deque[float] = deque(maxlen=int(config.ma_length))
        self._index_returns: deque[float] = deque(maxlen=int(config.ma_length))
        self._stock_ma = SimpleMovingAverage(int(config.ma_length))
        self._index_ma = SimpleMovingAverage(int(config.ma_length))
        self._last_index_close: float | None = None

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
        self.request_bars(self.config.trade_bar_type, start=start)
        self.request_bars(self.config.index_bar_type, start=start)
        self.subscribe_bars(self.config.trade_bar_type)
        self.subscribe_bars(self.config.index_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.config.index_bar_type:
                self._update_index(data.close.as_double())
            elif data.bar_type == self.config.trade_bar_type:
                self._update_trade(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.index_bar_type:
            self._update_index(bar.close.as_double())
            return
        if bar.bar_type != self.config.trade_bar_type or self.trade_instrument is None:
            return

        should_long = self._update_trade(bar.close.as_double(), trade=True)
        if should_long is None:
            return

        trade_id = self.config.trade_instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if should_long and not is_long and not self._has_pending():
            self._enter(bar.close.as_double())
        elif not should_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _update_index(self, close: float) -> None:
        self._index_closes.append(close)
        loopback = int(self.config.loopback)
        if len(self._index_closes) <= loopback:
            return
        prior = self._index_closes[0]
        if prior <= 0.0:
            return
        index_return = (close - prior) * 100.0 / close if close > 0.0 else 0.0
        self._index_returns.append(index_return)
        self._index_ma.update_raw(index_return)
        self._last_index_close = close

    def _update_trade(self, close: float, *, trade: bool) -> bool | None:
        self._trade_closes.append(close)
        loopback = int(self.config.loopback)
        if len(self._trade_closes) <= loopback:
            return None
        prior = self._trade_closes[0]
        if prior <= 0.0:
            return None
        stock_return = (close - prior) * 100.0 / close if close > 0.0 else 0.0
        self._stock_returns.append(stock_return)
        self._stock_ma.update_raw(stock_return)
        if not self._stock_ma.initialized or not self._index_ma.initialized:
            return None
        if not trade:
            return None
        return float(self._stock_ma.value) > float(self._index_ma.value)

    def _has_pending(self) -> bool:
        trade_id = self.config.trade_instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        assert self.trade_instrument is not None
        account = self.cache.account_for_venue(self.config.trade_instrument_id.venue)
        balance = account.balance_total(self.trade_instrument.settlement_currency) if account else None
        if balance is None:
            return
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.trade_instrument.multiplier)
        )
        try:
            qty = self.trade_instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.trade_instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def on_stop(self) -> None:
        for instrument_id in (self.config.trade_instrument_id, self.config.index_instrument_id):
            self.cancel_all_orders(instrument_id)
        self.close_all_positions(self.config.trade_instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.trade_bar_type)
        self.unsubscribe_bars(self.config.index_bar_type)

    def on_reset(self) -> None:
        self._trade_closes.clear()
        self._index_closes.clear()
        self._stock_returns.clear()
        self._index_returns.clear()
        self._stock_ma.reset()
        self._index_ma.reset()
        self._last_index_close = None
