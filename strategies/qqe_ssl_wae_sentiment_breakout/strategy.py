from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "qqe-ssl-wae-sentiment-breakout"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def wma_from_list(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = values[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def hma_from_series(series: list[float], period: int) -> float | None:
    if len(series) < period:
        return None
    half = max(1, period // 2)
    sqrt_p = max(1, round(sqrt(period)))
    raw: list[float] = []
    for end in range(period, len(series) + 1):
        segment = series[:end]
        wma_half = wma_from_list(segment, half)
        wma_full = wma_from_list(segment, period)
        if wma_half is None or wma_full is None:
            continue
        raw.append(2.0 * wma_half - wma_full)
    return wma_from_list(raw, sqrt_p)


def population_stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class QqeModTrack:
    """Single QQE MOD band track from Pine (RsiMa ratchet bands)."""

    def __init__(self, *, rsi_period: int, smoothing: int, qqe_factor: float) -> None:
        self.rsi = RelativeStrengthIndex(rsi_period, ma_type=MovingAverageType.WILDER)
        self.smoothing = smoothing
        self.qqe_factor = qqe_factor
        self.wilders = rsi_period * 2 - 1
        self._rsi_ma: float | None = None
        self._atr_rsi_ema: float | None = None
        self._dar_ema: float | None = None
        self._longband = 0.0
        self._shortband = 0.0
        self._trend = 1
        self._prev_rsi_ma: float | None = None
        self._prev_prev_rsi_ma: float | None = None
        self._prev_longband = 0.0
        self._prev_shortband = 0.0
        self._prev_prev_longband = 0.0
        self._prev_prev_shortband = 0.0

    def reset(self) -> None:
        self.rsi.reset()
        self._rsi_ma = None
        self._atr_rsi_ema = None
        self._dar_ema = None
        self._longband = 0.0
        self._shortband = 0.0
        self._trend = 1
        self._prev_rsi_ma = None
        self._prev_prev_rsi_ma = None
        self._prev_longband = 0.0
        self._prev_shortband = 0.0
        self._prev_prev_longband = 0.0
        self._prev_prev_shortband = 0.0

    def update(self, close: float) -> float | None:
        self.rsi.update_raw(close)
        if not self.rsi.initialized:
            return None
        rsi_raw = self.rsi.value * 100.0
        self._rsi_ma = ema_next(self._rsi_ma, rsi_raw, self.smoothing)
        if self._rsi_ma is None or self._prev_rsi_ma is None:
            self._prev_rsi_ma = self._rsi_ma
            return None
        atr_rsi = abs(self._prev_rsi_ma - self._rsi_ma)
        self._atr_rsi_ema = ema_next(self._atr_rsi_ema, atr_rsi, self.wilders)
        if self._atr_rsi_ema is None:
            self._prev_rsi_ma = self._rsi_ma
            return None
        self._dar_ema = ema_next(self._dar_ema, self._atr_rsi_ema, self.wilders)
        if self._dar_ema is None:
            self._prev_rsi_ma = self._rsi_ma
            return None
        dar = self._dar_ema * self.qqe_factor
        rs_index = self._rsi_ma
        new_long = rs_index - dar
        new_short = rs_index + dar
        if self._prev_rsi_ma > self._prev_longband and rs_index > self._prev_longband:
            self._longband = max(self._prev_longband, new_long)
        else:
            self._longband = new_long
        if self._prev_rsi_ma < self._prev_shortband and rs_index < self._prev_shortband:
            self._shortband = min(self._prev_shortband, new_short)
        else:
            self._shortband = new_short
        if (
            self._prev_prev_rsi_ma is not None
            and self._prev_prev_rsi_ma <= self._prev_prev_shortband
            and rs_index > self._prev_shortband
        ):
            self._trend = 1
        elif (
            self._prev_prev_rsi_ma is not None
            and self._prev_prev_longband <= self._prev_rsi_ma
            and self._prev_longband > rs_index
        ):
            self._trend = -1
        self._prev_prev_longband = self._prev_longband
        self._prev_prev_shortband = self._prev_shortband
        self._prev_prev_rsi_ma = self._prev_rsi_ma
        self._prev_longband = self._longband
        self._prev_shortband = self._shortband
        self._prev_rsi_ma = self._rsi_ma
        return self._longband if self._trend == 1 else self._shortband


class QqeSslWaeSentimentBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    qqe2_threshold: PositiveFloat = 3.0
    qqe_bb_length: PositiveInt = 50
    qqe_bb_mult: PositiveFloat = 0.35
    ssl_baseline_length: PositiveInt = 60
    ssl_channel_mult: PositiveFloat = 0.2
    ssl_exit_length: PositiveInt = 15
    wae_sensitivity: PositiveInt = 180
    wae_fast: PositiveInt = 20
    wae_slow: PositiveInt = 40
    wae_bb_length: PositiveInt = 20
    wae_bb_mult: PositiveFloat = 2.0
    swing_lookback: PositiveInt = 10
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QqeSslWaeSentimentBreakout(Strategy):
    """QQE MOD + SSL Hybrid + Waddah Attar triple-filter breakout.

    FMZ index 5293 (Triple-Indicators-Sentiment-Driven-Breakout-Strategy.md).
    Long when QQE green bar edge, price above SSL Keltner upper and baseline,
    and WAE trendUp exceeds explosion width; short symmetric on red QQE edge.
    Swing-low/high stop bracket on entry; profit exit on SSL exit-line cross.
    Source ``period: 1h`` maps to ``1-HOUR-LAST-EXTERNAL``. HMA/JMA SSL types
    approximated with HMA per Pine defaults. Managed ``order_fraction`` replaces
    Pine equity-risk position sizing. 2026-08-20 review: QQE trend cross uses
    t-2 bands; WAE t1 uses prior-bar MACD; SSL channel uses EMA(TR).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); entries only open when flat
    with no pending orders. The swing stop recorded at entry is checked on every
    completed bar; a hit cancels open orders and closes reduce-only, latching until
    flat with nothing pending. A position without a strategy record or without a
    recorded swing stop (for example after a restart) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction``
    replaces the prior ``notional_fraction``), exit latch and restart protection.
    """

    def __init__(self, config: QqeSslWaeSentimentBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._qqe1 = QqeModTrack(rsi_period=6, smoothing=6, qqe_factor=3.0)
        self._qqe2 = QqeModTrack(rsi_period=6, smoothing=5, qqe_factor=1.61)
        self._closes: deque[float] = deque(maxlen=max(int(config.qqe_bb_length), int(config.ssl_baseline_length)) + 5)
        self._highs: deque[float] = deque(maxlen=int(config.ssl_exit_length) + 5)
        self._lows: deque[float] = deque(maxlen=int(config.ssl_exit_length) + 5)
        self._range_ema: float | None = None
        self._wae_closes: deque[float] = deque(maxlen=int(config.wae_bb_length) + 2)
        self._wae_fast_ema: float | None = None
        self._wae_slow_ema: float | None = None
        self._prev_wae_macd: float | None = None
        self._bb_tl_history: deque[float] = deque(maxlen=int(config.qqe_bb_length))
        self._prev_qqe_green = False
        self._prev_qqe_red = False
        self._hlv3 = 0
        self._prev_ssl_exit = 0.0
        self._prev_close = 0.0
        self._stop_price = 0.0
        self._exit_pending = False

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            self._stop_price = 0.0
        if signals is None:
            return

        if (is_long and signals["exit_long"] or is_short and signals["exit_short"]) and (
            self._open_pnl_positive(close)
        ):
            # Profit-only SSL exit-line cross; no entry while the close is pending.
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            return

        if self._has_pending() or in_position:
            return

        lookback = int(self.config.swing_lookback)
        if signals["long_entry"]:
            swing_low = min(list(self._lows)[-lookback:]) if len(self._lows) >= lookback else low
            self._stop_price = swing_low
            self._enter(OrderSide.BUY, close)
        elif signals["short_entry"]:
            swing_high = max(list(self._highs)[-lookback:]) if len(self._highs) >= lookback else high
            self._stop_price = swing_high
            self._enter(OrderSide.SELL, close)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Swing stop recorded at entry; a missing stop or strategy record means exit."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions or self._stop_price <= 0.0:
            # No strategy record or no recorded swing stop (e.g. after a restart):
            # exit rather than hold unprotected.
            return True
        return low <= self._stop_price if is_long else high >= self._stop_price

    def _open_pnl_positive(self, close: float) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        pos = positions[0]
        avg = float(pos.avg_px_open)
        qty = float(pos.signed_qty)
        if qty > 0.0:
            return close > avg
        if qty < 0.0:
            return close < avg
        return False

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        true_range = max(high - low, abs(high - prev_close), abs(low - prev_close)) if prev_close else high - low
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._range_ema = ema_next(self._range_ema, true_range, int(self.config.ssl_baseline_length))
        self._wae_closes.append(close)

        tl1 = self._qqe1.update(close)
        tl2 = self._qqe2.update(close)
        if tl1 is None or tl2 is None:
            return None

        rsi_ma1 = self._qqe1._rsi_ma
        rsi_ma2 = self._qqe2._rsi_ma
        if rsi_ma1 is None or rsi_ma2 is None:
            return None

        self._bb_tl_history.append(tl1 - 50.0)
        bb_len = int(self.config.qqe_bb_length)
        if len(self._bb_tl_history) < bb_len:
            return None
        basis_vals = list(self._bb_tl_history)[-bb_len:]
        basis = sum(basis_vals) / bb_len
        dev = float(self.config.qqe_bb_mult) * population_stdev(basis_vals)
        upper = basis + dev
        greenbar2 = (rsi_ma1 - 50.0) > upper
        lower = basis - dev
        redbar2 = (rsi_ma1 - 50.0) < lower
        threshold2 = float(self.config.qqe2_threshold)
        greenbar1 = (rsi_ma2 - 50.0) > threshold2
        redbar1 = (rsi_ma2 - 50.0) < -threshold2
        qqe_green = greenbar1 and greenbar2
        qqe_red = redbar1 and redbar2
        qqe_buy = qqe_green and not self._prev_qqe_green
        qqe_sell = qqe_red and not self._prev_qqe_red
        self._prev_qqe_green = qqe_green
        self._prev_qqe_red = qqe_red

        ssl_len = int(self.config.ssl_baseline_length)
        if len(self._closes) < ssl_len:
            return None
        close_series = list(self._closes)
        bbmc = hma_from_series(close_series, ssl_len)
        keltma = hma_from_series(close_series, ssl_len)
        if bbmc is None or keltma is None:
            return None
        if self._range_ema is None:
            return None
        range_ema = self._range_ema
        multy = float(self.config.ssl_channel_mult)
        upperk = keltma + range_ema * multy
        lowerk = keltma - range_ema * multy
        ssl_buy = close > upperk and close > bbmc
        ssl_sell = close < lowerk and close < bbmc

        exit_len = int(self.config.ssl_exit_length)
        exit_high = hma_from_series(list(self._highs), exit_len)
        exit_low = hma_from_series(list(self._lows), exit_len)
        if exit_high is None or exit_low is None:
            return None
        if close > exit_high:
            self._hlv3 = 1
        elif close < exit_low:
            self._hlv3 = -1
        ssl_exit = exit_high if self._hlv3 < 0 else exit_low
        base_cross_short = crossed_over(self._prev_ssl_exit, prev_close, ssl_exit, close)
        base_cross_long = crossed_over(prev_close, self._prev_ssl_exit, close, ssl_exit)
        self._prev_ssl_exit = ssl_exit
        self._prev_close = close

        wae_len = int(self.config.wae_bb_length)
        if len(self._wae_closes) < wae_len + 1:
            return None
        self._wae_fast_ema = ema_next(self._wae_fast_ema, close, int(self.config.wae_fast))
        self._wae_slow_ema = ema_next(self._wae_slow_ema, close, int(self.config.wae_slow))
        if self._wae_fast_ema is None or self._wae_slow_ema is None:
            return None
        macd_now = self._wae_fast_ema - self._wae_slow_ema
        if self._prev_wae_macd is None:
            self._prev_wae_macd = macd_now
            return None
        t1 = (macd_now - self._prev_wae_macd) * float(self.config.wae_sensitivity)
        self._prev_wae_macd = macd_now
        wae_window = list(self._wae_closes)[-wae_len:]
        bb_basis = sum(wae_window) / wae_len
        bb_dev = float(self.config.wae_bb_mult) * population_stdev(wae_window)
        e1 = (bb_basis + bb_dev) - (bb_basis - bb_dev)
        trend_up = t1 if t1 >= 0.0 else 0.0
        trend_down = (-t1) if t1 < 0.0 else 0.0
        wae_buy = trend_up > 0.0 and trend_up > e1
        wae_sell = trend_down > 0.0 and trend_down > e1

        if not trade:
            return None
        return {
            "long_entry": qqe_buy and ssl_buy and wae_buy,
            "short_entry": qqe_sell and ssl_sell and wae_sell,
            "exit_long": base_cross_short,
            "exit_short": base_cross_long,
        }

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._qqe1.reset()
        self._qqe2.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._range_ema = None
        self._wae_closes.clear()
        self._wae_fast_ema = None
        self._wae_slow_ema = None
        self._prev_wae_macd = None
        self._bb_tl_history.clear()
        self._prev_qqe_green = False
        self._prev_qqe_red = False
        self._hlv3 = 0
        self._prev_ssl_exit = 0.0
        self._prev_close = 0.0
        self._stop_price = 0.0
        self._exit_pending = False
