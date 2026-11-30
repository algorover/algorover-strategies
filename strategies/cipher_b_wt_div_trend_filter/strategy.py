from __future__ import annotations

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def rsi_value(closes: deque[float], period: int) -> float | None:
    if len(closes) < period + 1:
        return None
    window = list(closes)[-(period + 1) :]
    deltas = [window[i] - window[i - 1] for i in range(1, len(window))]
    gains = sum(delta for delta in deltas if delta > 0) / period
    losses = sum(-delta for delta in deltas if delta < 0) / period
    if losses == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + gains / losses)


class CipherBWtDivTrendFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.30
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0

    instrument_id: InstrumentId
    bar_type: BarType
    filter_instrument_id: InstrumentId | None = None
    wt_channel_length: PositiveInt = 9
    wt_average_length: PositiveInt = 12
    wt_ma_length: PositiveInt = 3
    wt_os_level: float = -53.0
    wt_ob_level: float = 53.0
    wt_os_level3: float = -75.0
    wt_div_os_level: float = -65.0
    wt_div_ob_level: float = 45.0
    local_ema_length: PositiveInt = 20
    global_sma_length: PositiveInt = 142
    rsi_length: PositiveInt = 14
    take_profit_pct: PositiveFloat = 0.95
    stop_loss_pct: PositiveFloat = 5.0
    only_divergence_long: bool = True
    only_divergence_short: bool = True
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60


class CipherBWtDivTrendFilter(Strategy):
    """Cipher_B WT divergence entries with double trend filter and brackets.

    FMZ index 3183 (Quantitative-Trading-Strategy-Based-on-Double-Trend-Filter.md).
    Default Pine: long on WT bull divergence or gold buy with local EMA(20) and
    global BTC SMA filter; short on WT bear divergence with inverse filters;
    percent TP/SL brackets. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Deviation: global BTC SMA(1700)@5m approximated as SMA(142) on 1h BTC bars;
    optional ``filter_instrument_id`` uses a second bar stream when set.
    Changelog 2026-08-13: fix global regime bearish using prior-bar SMA after bullish update.
    """

    def __init__(self, config: CipherBWtDivTrendFilterConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        filter_id = config.filter_instrument_id or config.instrument_id
        bar_suffix = str(config.bar_type).split(f"{config.instrument_id}-", 1)[1]
        self._filter_bar_type = BarType.from_str(f"{filter_id}-{bar_suffix}")
        self._same_filter_stream = self._filter_bar_type == config.bar_type
        self._esa: float | None = None
        self._d: float | None = None
        self._wt1: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=int(config.wt_ma_length))
        self._wt2_history: deque[float] = deque(maxlen=200)
        self._high_history: deque[float] = deque(maxlen=200)
        self._low_history: deque[float] = deque(maxlen=200)
        self._closes: deque[float] = deque(maxlen=int(config.rsi_length) + 5)
        self._local_ema = ExponentialMovingAverage(int(config.local_ema_length))
        self._global_sma = SimpleMovingAverage(int(config.global_sma_length))
        self._prev_wt: dict[str, float] | None = None
        self._filter_closes: deque[float] = deque(maxlen=2)
        self._prev_global_sma: float | None = None
        self._last_fractal_top: tuple[float, float] | None = None
        self._last_fractal_bot: tuple[float, float] | None = None
        self._last_bot_rsi: float | None = None
        self._entry_price: float | None = None
        self._take_profit_price: float | None = None
        self._stop_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if not self._same_filter_stream:
            self.request_bars(self._filter_bar_type, start=start)
            self.subscribe_bars(self._filter_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(bar=data, trade=False)
            elif data.bar_type == self._filter_bar_type:
                self._advance_filter(bar=data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self._filter_bar_type and not self._same_filter_stream:
            self._advance_filter(bar=bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance_signal(bar=bar, trade=True)

    def _advance_filter(self, *, bar: Bar) -> None:
        close = bar.close.as_double()
        self._filter_closes.append(close)
        self._global_sma.update_raw(close)

    def _advance_signal(self, *, bar: Bar, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        ap = (high + low + close) / 3.0
        prior = self._prev_wt
        self._closes.append(close)
        self._local_ema.update_raw(close)
        if self._same_filter_stream:
            self._advance_filter(bar=bar)

        n1 = int(self.config.wt_channel_length)
        n2 = int(self.config.wt_average_length)
        self._esa = ema_next(self._esa, ap, n1)
        self._d = ema_next(self._d, abs(ap - self._esa), n1)
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        self._wt1 = ema_next(self._wt1, ci, n2)
        if self._wt1 is None:
            return
        self._wt1_history.append(self._wt1)
        if len(self._wt1_history) < self.config.wt_ma_length:
            return
        wt2 = sum(self._wt1_history) / len(self._wt1_history)
        self._wt2_history.append(wt2)
        self._high_history.append(high)
        self._low_history.append(low)
        state = {"wt1": float(self._wt1), "wt2": float(wt2)}
        self._update_fractals(wt2=wt2, high=high, low=low)

        if trade and self._has_pending():
            self._prev_wt = state
            return

        if trade and (self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(self.config.instrument_id)):
            self._manage_brackets(close=close)
            self._prev_wt = state
            return

        if prior is None or not self._local_ema.initialized:
            self._prev_wt = state
            return

        wt_cross = crossed_over(prior["wt1"], prior["wt2"], state["wt1"], state["wt2"]) or crossed_under(
            prior["wt1"],
            prior["wt2"],
            state["wt1"],
            state["wt2"],
        )
        wt_cross_up = state["wt2"] - state["wt1"] <= 0
        wt_cross_down = state["wt2"] - state["wt1"] >= 0
        wt_oversold = state["wt2"] <= self.config.wt_os_level
        wt_overbought = state["wt2"] >= self.config.wt_ob_level

        bull_div, bear_div = self._divergence_signals()
        buy_signal = wt_cross and wt_cross_up and wt_oversold
        sell_signal = wt_cross and wt_cross_down and wt_overbought
        buy_signal_div = bull_div
        sell_signal_div = bear_div
        gold_buy = self._gold_buy(wt2=wt2, bull_div=bull_div)

        if self.config.only_divergence_long:
            valid_low = buy_signal_div or gold_buy
        else:
            valid_low = buy_signal or buy_signal_div or gold_buy
        if self.config.only_divergence_short:
            valid_high = sell_signal_div
        else:
            valid_high = sell_signal or sell_signal_div

        regime, reverse_regime = self._regime_flags()
        regime_local = close > float(self._local_ema.value)
        reverse_regime_local = close < float(self._local_ema.value)

        flat = not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(
            self.config.instrument_id,
        )
        valid_long = (
            self.config.allow_long
            and flat
            and trade
            and valid_low
            and regime_local
            and regime
        )
        valid_short = (
            self.config.allow_short
            and flat
            and trade
            and valid_high
            and reverse_regime_local
            and reverse_regime
        )

        if valid_long:
            tp_pct = float(self.config.take_profit_pct) / 100.0
            sl_pct = float(self.config.stop_loss_pct) / 100.0
            self._entry_price = close
            self._take_profit_price = close * (1.0 + tp_pct)
            self._stop_price = close * (1.0 - sl_pct)
            self._enter(OrderSide.BUY, close)
        elif valid_short:
            tp_pct = float(self.config.take_profit_pct) / 100.0
            sl_pct = float(self.config.stop_loss_pct) / 100.0
            self._entry_price = close
            self._take_profit_price = close * (1.0 - tp_pct)
            self._stop_price = close * (1.0 + sl_pct)
            self._enter(OrderSide.SELL, close)

        self._prev_wt = state

    def _regime_flags(self) -> tuple[bool, bool]:
        if not self._global_sma.initialized or not self._filter_closes:
            return False, False
        sma = float(self._global_sma.value)
        current = self._filter_closes[-1]
        prev_close = self._filter_closes[-2] if len(self._filter_closes) > 1 else current
        prev_sma = self._prev_global_sma if self._prev_global_sma is not None else sma
        self._prev_global_sma = sma
        bullish = current > sma or prev_close > prev_sma
        bearish = current < sma or prev_close < prev_sma
        return bullish, bearish

    def _update_fractals(self, *, wt2: float, high: float, low: float) -> None:
        values = list(self._wt2_history)
        highs = list(self._high_history)
        lows = list(self._low_history)
        if len(values) < 5:
            return
        i = len(values) - 1
        v4, v3, v2, v1, v0 = values[i - 4], values[i - 3], values[i - 2], values[i - 1], values[i]
        top = v4 < v2 and v3 < v2 and v2 > v1 and v2 > v0
        bot = v4 > v2 and v3 > v2 and v2 < v1 and v2 < v0
        if top and v2 >= self.config.wt_div_ob_level:
            prev_wt, prev_high = self._last_fractal_top or (v2, highs[i - 2])
            bear = highs[i - 2] > prev_high and v2 < prev_wt
            self._last_fractal_top = (v2, highs[i - 2])
            self._last_bear_div = bear
        if bot and v2 <= self.config.wt_div_os_level:
            prev_wt, prev_low = self._last_fractal_bot or (v2, lows[i - 2])
            bull = lows[i - 2] < prev_low and v2 > prev_wt
            self._last_fractal_bot = (v2, lows[i - 2])
            self._last_bull_div = bull
            rsi = rsi_value(self._closes, int(self.config.rsi_length))
            if rsi is not None:
                self._last_bot_rsi = rsi

    def _divergence_signals(self) -> tuple[bool, bool]:
        bull = getattr(self, "_last_bull_div", False)
        bear = getattr(self, "_last_bear_div", False)
        self._last_bull_div = False
        self._last_bear_div = False
        return bull, bear

    def _gold_buy(self, *, wt2: float, bull_div: bool) -> bool:
        if not bull_div or self._last_fractal_bot is None:
            return False
        wt_low_prev, _ = self._last_fractal_bot
        rsi = self._last_bot_rsi
        return (
            wt_low_prev <= self.config.wt_os_level3
            and wt2 > self.config.wt_os_level3
            and wt_low_prev - wt2 <= -5.0
            and rsi is not None
            and rsi < 30.0
        )

    def _manage_brackets(self, *, close: float) -> None:
        if self._take_profit_price is None or self._stop_price is None:
            return
        if self.portfolio.is_net_long(self.config.instrument_id):
            if close >= self._take_profit_price or close <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
        elif self.portfolio.is_net_short(self.config.instrument_id):
            if close <= self._take_profit_price or close >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()

    def _clear_brackets(self) -> None:
        self._entry_price = None
        self._take_profit_price = None
        self._stop_price = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="cipher-b-wt-div-trend-filter", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cipher-b-wt-div-trend-filter", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        if not self._same_filter_stream:
            self.unsubscribe_bars(self._filter_bar_type)

    def on_reset(self) -> None:
        self._esa = None
        self._d = None
        self._wt1 = None
        self._wt1_history.clear()
        self._wt2_history.clear()
        self._high_history.clear()
        self._low_history.clear()
        self._closes.clear()
        self._local_ema.reset()
        self._global_sma.reset()
        self._prev_wt = None
        self._filter_closes.clear()
        self._prev_global_sma = None
        self._last_fractal_top = None
        self._last_fractal_bot = None
        self._last_bot_rsi = None
        self._clear_brackets()
