from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class MartingaleDropDoubleLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_bars: PositiveInt = 15
    drop_ratio: PositiveFloat = 0.95
    take_profit_ratio: PositiveFloat = 1.05
    base_leg_fraction: PositiveFloat = 0.01
    max_doublings: PositiveInt = 10
    warmup_days: PositiveInt = 30


class MartingaleDropDoubleLong(Strategy):
    """Martingale DCA long on close drop from lookback peak; flat at average TP.

    FMZ index 3705 (Grid-based-Position-Accumulation-Strategy-Based-on-Martingale-Theory.md).
    Executable Pine: buy when ``close / ta.highest(close, lookback) < drop_ratio``;
    leg size doubles after each add; weighted average take-profit at
    ``take_profit_ratio``; force flat after ``max_doublings``. Integer Pine lots
    replaced with ``base_leg_fraction`` times ``2**doubling_count``. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-17 review: match Pine bar order (buy → max-doubling close → TP);
    do not reset cycle at bar end while legs are pending fill.
    """

    def __init__(self, config: MartingaleDropDoubleLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.lookback_bars))
        self._total_cost = 0.0
        self._total_qty = 0.0
        self._doubling_count = 0
        self._frozen_equity: float | None = None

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
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        self._closes.append(close)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if (
            self._doubling_count > 0
            and not is_long
            and not self._has_pending()
        ):
            self._reset_cycle()

        if len(self._closes) < int(self.config.lookback_bars):
            return

        peak = max(self._closes)
        price_change = close / peak if peak > 0.0 else 1.0
        if price_change < float(self.config.drop_ratio):
            self._add_leg(close)

        if self._doubling_count >= int(self.config.max_doublings):
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_cycle()
                return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and self._total_qty > 0.0:
            avg_price = self._total_cost / self._total_qty
            tp_price = avg_price * float(self.config.take_profit_ratio)
            if high >= tp_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_cycle()

    def _add_leg(self, close: float) -> None:
        fraction = float(self.config.base_leg_fraction) * (2.0 ** self._doubling_count)
        quantity = self._qty(close, fraction)
        if quantity is None:
            return
        qty = float(quantity)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._total_cost += close * qty
        self._total_qty += qty
        self._doubling_count += 1

    def _reset_cycle(self) -> None:
        self._total_cost = 0.0
        self._total_qty = 0.0
        self._doubling_count = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, fraction: float):
        assert self.instrument is not None
        if self._frozen_equity is None:
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            balance = account.balance_total(self.instrument.settlement_currency) if account else None
            if balance is None:
                return None
            self._frozen_equity = balance.as_double()
        raw = self._frozen_equity * fraction / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._reset_cycle()
        self._frozen_equity = None
