from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def roc_pct(value: float, prev: float) -> float:
    if prev == 0.0:
        return 0.0
    return (value - prev) / prev * 100.0


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sample_stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var)


class KalmanRatioMeanRevertConfig(StrategyConfig, frozen=True):
    context_instrument_id: InstrumentId
    context_bar_type: BarType
    trade_instrument_id: InstrumentId
    trade_bar_type: BarType
    sharpness: PositiveFloat = 1.0
    kalman_k: PositiveFloat = 1.0
    stdev_length: PositiveInt = 20
    volume_ema_length: PositiveInt = 10
    notional_fraction: PositiveFloat = 0.3
    warmup_days: PositiveInt = 5


class KalmanRatioMeanRevert(Strategy):
    """Kalman-filtered ROC ratio mean reversion with volume filter.

    FMZ index 3106 (Transitive-Ratio-Trading-Strategy-Based-on-Kalman-Filter-and-Mean-Reversion.md).
    Ratio = roc(trade)/abs(roc(context)); Kalman smooth; long below lower band, short above
    upper band when volume >= EMA(volume). Dual-instrument BTC context / ETH trade.
    Chart TF 1m per Pine backtest period.

    Changelog 2026-08-13: logic review — entry direction matches Pine; no code change.
    """

    def __init__(self, config: KalmanRatioMeanRevertConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.trade_instrument: Instrument | None = None
        self._context_close = 0.0
        self._context_prev_close: float | None = None
        self._trade_prev_close: float | None = None
        self._kfilt = 0.0
        self._velocity = 0.0
        self._kfilt_initialized = False
        self._kfilt_history: deque[float] = deque(maxlen=int(config.stdev_length) + 4)
        self._prev_kfilt = 0.0
        self._volume_ema: float | None = None
        self._last_trade_close = 0.0

    def on_start(self) -> None:
        self.trade_instrument = self.cache.instrument(self.config.trade_instrument_id)
        if self.trade_instrument is None:
            self.log.error("Trade instrument unavailable")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.context_bar_type, start=start)
        self.request_bars(self.config.trade_bar_type, start=start)
        self.subscribe_bars(self.config.context_bar_type)
        self.subscribe_bars(self.config.trade_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.config.context_bar_type:
                self._ingest_context(data.close.as_double(), update_only=True)
            elif data.bar_type == self.config.trade_bar_type:
                self._ingest_trade(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.context_bar_type:
            self._ingest_context(bar.close.as_double(), update_only=True)
        elif bar.bar_type == self.config.trade_bar_type:
            self._ingest_trade(bar, trade=True)

    def _ingest_context(self, close: float, *, update_only: bool) -> None:
        if self._context_close > 0.0:
            self._context_prev_close = self._context_close
        elif self._context_prev_close is None:
            self._context_prev_close = close
        self._context_close = close

    def _ingest_trade(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._last_trade_close = close
        if self._trade_prev_close is None or self._context_prev_close is None:
            self._trade_prev_close = close
            return

        trade_roc = roc_pct(close, self._trade_prev_close)
        context_roc = roc_pct(self._context_close, self._context_prev_close)
        denom = abs(context_roc)
        src = trade_roc / denom if denom > 0.0 else 0.0

        prev_kfilt = self._kfilt if self._kfilt_initialized else src
        distance = src - prev_kfilt
        error = prev_kfilt + distance * math.sqrt(
            float(self.config.sharpness) * float(self.config.kalman_k) / 100.0,
        )
        self._velocity = self._velocity + distance * float(self.config.kalman_k) / 100.0
        self._prev_kfilt = prev_kfilt
        self._kfilt = error + self._velocity
        self._kfilt_initialized = True
        self._kfilt_history.append(self._kfilt)
        self._volume_ema = ema_next(self._volume_ema, volume, int(self.config.volume_ema_length))

        if trade and not self._has_pending():
            self._evaluate_signals(volume)

        self._trade_prev_close = close

    def _evaluate_signals(self, volume: float) -> None:
        if len(self._kfilt_history) < int(self.config.stdev_length):
            return
        stdev = sample_stdev(list(self._kfilt_history)[-int(self.config.stdev_length) :])
        upper = self._prev_kfilt + 2.0 * stdev
        lower = self._prev_kfilt - 2.0 * stdev
        vol_ok = self._volume_ema is not None and volume >= self._volume_ema

        trade_id = self.config.trade_instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if self._kfilt <= lower and vol_ok:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY)
        elif self._kfilt >= upper and vol_ok:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL)

    def _enter(self, side: OrderSide) -> None:
        quantity = self._qty(self._last_trade_close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.trade_instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        trade_id = self.config.trade_instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.trade_instrument is not None
        account = self.cache.account_for_venue(self.config.trade_instrument_id.venue)
        balance = account.balance_total(self.trade_instrument.settlement_currency) if account else None
        if balance is None or price <= 0.0:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.trade_instrument.multiplier)
        )
        try:
            return self.trade_instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        for instrument_id in (self.config.context_instrument_id, self.config.trade_instrument_id):
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.context_bar_type)
        self.unsubscribe_bars(self.config.trade_bar_type)

    def on_reset(self) -> None:
        self._context_close = 0.0
        self._context_prev_close = None
        self._trade_prev_close = None
        self._kfilt = 0.0
        self._velocity = 0.0
        self._kfilt_initialized = False
        self._kfilt_history.clear()
        self._prev_kfilt = 0.0
        self._volume_ema = None
        self._last_trade_close = 0.0
