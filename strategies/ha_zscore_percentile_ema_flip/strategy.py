from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


def _percentile_linear(values: deque[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return sqrt(var)


class HaZscorePercentileEmaFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ha_ema_length: PositiveInt = 10
    zscore_length: PositiveInt = 25
    ema_score_length: PositiveInt = 20
    percentile_length: PositiveInt = 50
    percentile_low: PositiveFloat = 10.0
    percentile_mid: PositiveFloat = 50.0
    percentile_high: PositiveFloat = 90.0
    highest_length: PositiveInt = 100
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 120


class HaZscorePercentileEmaFlip(Strategy):
    """Heikin-Ashi EMA Z-score with percentile EMA thresholds long/short flip.

    FMZ index 5702 (The-Gaussian-Moving-Average-Trading-Strategy.md). ``score`` is
    Z-score of EMA(Heikin close, 10) over 25 bars; ``emaScore`` is EMA(score, 20).
    Long on score cross above lower percentile or emaScore cross above median; short
    on emaScore cross under upper, lower, or 100-bar highest. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``.
    Review fix 2026-08-21: ``addOn`` may pyramid long while already net long (Pine ``LongNR2``).
    """

    def __init__(self, config: HaZscorePercentileEmaFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ha_ema = ExponentialMovingAverage(int(config.ha_ema_length))
        self._score_ema = ExponentialMovingAverage(int(config.ema_score_length))
        z_len = int(config.zscore_length)
        self._ema_samples: deque[float] = deque(maxlen=z_len)
        self._ema_scores: deque[float] = deque(maxlen=int(config.highest_length))
        self._ha_open: float | None = None
        self._prev_score = 0.0
        self._prev_ema_score = 0.0
        self._prev_lower = 0.0
        self._prev_middle = 0.0
        self._prev_upper = 0.0
        self._prev_highest = 0.0
        self._initialized_signals = False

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
        long_sig, short_sig, add_on = signals

        if long_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
            if short_sig and is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            elif not is_long:
                self._enter(OrderSide.BUY, close)
                is_long = True
        if add_on and not short_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
            self._enter(OrderSide.BUY, close)
            is_long = True
        if short_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            if long_sig and is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        low = bar.low.as_double()
        c = bar.close.as_double()
        ha_close = (o + h + low + c) / 4.0
        if self._ha_open is None:
            self._ha_open = (o + c) / 2.0
        else:
            self._ha_open = (self._ha_open + ha_close) / 2.0

        self._ha_ema.update_raw(ha_close)
        if not self._ha_ema.initialized:
            return None
        ema_val = float(self._ha_ema.value)
        self._ema_samples.append(ema_val)
        z_len = int(self.config.zscore_length)
        stdev = _pine_stdev(self._ema_samples, z_len)
        if stdev is None or stdev == 0.0:
            return None
        window = list(self._ema_samples)[-z_len:]
        mean = sum(window) / z_len
        score = (ema_val - mean) / stdev

        self._score_ema.update_raw(score)
        if not self._score_ema.initialized:
            return None
        ema_score = float(self._score_ema.value)
        self._ema_scores.append(ema_score)
        pct_len = int(self.config.percentile_length)
        if len(self._ema_scores) < pct_len:
            return None

        pct_window = deque(list(self._ema_scores)[-pct_len:], maxlen=pct_len)
        lower = _percentile_linear(pct_window, float(self.config.percentile_low))
        middle = _percentile_linear(pct_window, float(self.config.percentile_mid))
        upper = _percentile_linear(pct_window, float(self.config.percentile_high))
        if lower is None or middle is None or upper is None:
            return None
        highest = max(list(self._ema_scores)[-int(self.config.highest_length) :])

        long_sig = short_sig = add_on = False
        if trade and self._initialized_signals:
            long_sig = _crossed_over(self._prev_score, self._prev_lower, score, lower) or _crossed_over(
                self._prev_ema_score,
                self._prev_middle,
                ema_score,
                middle,
            )
            add_on = _crossed_over(self._prev_score, self._prev_highest, score, highest)
            short_sig = (
                _crossed_under(self._prev_ema_score, self._prev_upper, ema_score, upper)
                or _crossed_under(self._prev_ema_score, self._prev_lower, ema_score, lower)
                or _crossed_under(self._prev_ema_score, self._prev_highest, ema_score, highest)
            )

        self._prev_score = score
        self._prev_ema_score = ema_score
        self._prev_lower = lower
        self._prev_middle = middle
        self._prev_upper = upper
        self._prev_highest = highest
        self._initialized_signals = True
        if not trade:
            return None
        return long_sig, short_sig, add_on

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_reset(self) -> None:
        self._ha_ema.reset()
        self._score_ema.reset()
        self._ema_samples.clear()
        self._ema_scores.clear()
        self._ha_open = None
        self._initialized_signals = False
