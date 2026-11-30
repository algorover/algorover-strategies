from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def in_hour_window(ts_ns: int, start_hour: int, end_hour: int) -> bool:
    hour = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).hour
    return start_hour <= hour < end_hour


class RsiWindowScaleAvgTpFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    buy_level: PositiveFloat = 30.0
    sell_level: PositiveFloat = 70.0
    scale_distance_pct: PositiveFloat = 0.00001
    take_profit_pct: PositiveFloat = 0.000015
    start_hour: PositiveInt = 2
    end_hour: PositiveInt = 4
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class RsiWindowScaleAvgTpFlip(Strategy):
    """RSI hour-window entries with adverse scaling and average-price take-profit.

    FMZ index 4142 (Multi-level-Indicator-Overlapping-RSI-Trading-Strategy.md).
    Long when RSI<=30, short when RSI>=70 inside hour window; scale on adverse move;
    exit at average entry plus take-profit offset. Pine point distances converted to
    percent of price (1.0/1.5 at ~100k BTC). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: RsiWindowScaleAvgTpFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)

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
        if self._has_pending():
            return
        rsi = self._advance(bar, trade=True)
        if rsi is None:
            return
        if not in_hour_window(bar.ts_event, int(self.config.start_hour), int(self.config.end_hour)):
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        avg = self._avg_entry()

        if is_long and avg is not None:
            tp = avg * (1.0 + float(self.config.take_profit_pct))
            if high >= tp:
                self.close_all_positions(trade_id, reduce_only=True)
                return
            if close <= avg * (1.0 - float(self.config.scale_distance_pct)):
                self._enter(OrderSide.BUY, close)
                return

        if is_short and avg is not None:
            tp = avg * (1.0 - float(self.config.take_profit_pct))
            if low <= tp:
                self.close_all_positions(trade_id, reduce_only=True)
                return
            if close >= avg * (1.0 + float(self.config.scale_distance_pct)):
                self._enter(OrderSide.SELL, close)
                return

        if not is_long and not is_short:
            if rsi <= float(self.config.buy_level):
                self._enter(OrderSide.BUY, close)
            elif rsi >= float(self.config.sell_level):
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> float | None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        value = float(self._rsi.value)
        if not trade:
            return None
        return value

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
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
