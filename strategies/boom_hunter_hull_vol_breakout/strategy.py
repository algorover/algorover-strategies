from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import cos, exp, pi, sin, sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def population_stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return sqrt(variance)


def wma_last(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(value * weight for value, weight in zip(window, weights)) / sum(weights)


def hma_last(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_len = max(1, round(sqrt(length)))
    if len(values) < length:
        return None
    raw_series: list[float] = []
    items = list(values)
    for end in range(length, len(items) + 1):
        segment = items[end - length : end]
        seg_deque: deque[float] = deque(segment, maxlen=length)
        wma_half = wma_last(seg_deque, half)
        wma_full = wma_last(seg_deque, length)
        if wma_half is None or wma_full is None:
            continue
        raw_series.append(2.0 * wma_half - wma_full)
    if len(raw_series) < sqrt_len:
        return None
    tail = deque(raw_series[-sqrt_len:], maxlen=sqrt_len)
    return wma_last(tail, sqrt_len)


class EotFilter:
    """Boom Hunter quotient filter (EOT 1/2) with persistent Pine ``var`` state."""

    def __init__(self, *, lp_period: int, k: float) -> None:
        self.lp_period = lp_period
        self.k = k
        self._alpha_hp = (
            cos(0.707 * 2.0 * pi / 100.0) + sin(0.707 * 2.0 * pi / 100.0) - 1.0
        ) / cos(0.707 * 2.0 * pi / 100.0)
        a1 = exp(-1.414 * pi / lp_period)
        b1 = 2.0 * a1 * cos(1.414 * pi / lp_period)
        self._c2 = b1
        self._c3 = -a1 * a1
        self._c1 = 1.0 - self._c2 - self._c3
        self._prev_close1 = 0.0
        self._prev_close2 = 0.0
        self._hp1 = 0.0
        self._hp2 = 0.0
        self._filt1 = 0.0
        self._filt2 = 0.0
        self._peak = 0.0

    def update(self, close: float) -> float:
        hp = (1.0 - self._alpha_hp / 2.0) ** 2 * (
            close - 2.0 * self._prev_close1 + self._prev_close2
        ) + 2.0 * (1.0 - self._alpha_hp) * self._hp1 - (1.0 - self._alpha_hp) ** 2 * self._hp2
        filt = self._c1 * (hp + self._hp1) / 2.0 + self._c2 * self._filt1 + self._c3 * self._filt2
        peak = 0.991 * self._peak
        if abs(filt) > peak:
            peak = abs(filt)
        normalized = filt / peak if peak != 0.0 else 0.0
        quotient = (normalized + self.k) / (self.k * normalized + 1.0) if self.k != 0.0 else normalized

        self._prev_close2 = self._prev_close1
        self._prev_close1 = close
        self._hp2 = self._hp1
        self._hp1 = hp
        self._filt2 = self._filt1
        self._filt1 = filt
        self._peak = peak
        return quotient * 60.0 + 50.0

    def reset(self) -> None:
        self.__init__(lp_period=self.lp_period, k=self.k)


class BoomHunterHullVolBreakoutConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_length: PositiveInt = 200
    hull_length_mult: PositiveFloat = 2.4
    vol_length: PositiveInt = 80
    swing_length: PositiveInt = 20
    profit_factor: PositiveFloat = 3.0
    trigger_length: PositiveInt = 1
    lp_period: PositiveInt = 6
    k1: float = 0.0
    lp_period2: PositiveInt = 28
    k2: PositiveFloat = 0.3
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 520


class BoomHunterHullVolBreakout(Strategy):
    """Boom Hunter + Hull Suite + volatility oscillator breakout.

    FMZ index 3118 (基于压缩指标的多时间框架交易策略Multi-Timeframe-Trend-Trading-Strategy-Based-on-Compressed-Indicators.md).
    Long when Boom Hunter trigger crosses above quotient2, Hull trend is up
    (``MHULL > SHULL`` and ``close > MHULL``), and ``close-open`` exceeds its
    rolling stdev; short symmetric. Swing/ATR bracket stop and R-multiple take
    profit on entry. Source ``period: 1h`` (optional HTF Hull off) →
    ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine risk-based qty.

    Changelog 2026-08-13: initial port; HTF Hull disabled (``useHtf=false``).
    Changelog 2026-08-13: widen close history so HMA(480) can initialize.
    """

    def __init__(self, config: BoomHunterHullVolBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hull_len = int(config.hull_length * config.hull_length_mult)
        self._hull_len = hull_len
        hull_sqrt = max(1, round(sqrt(hull_len)))
        # HMA needs ``length + round(sqrt(length)) - 1`` closes before first value.
        self._closes: deque[float] = deque(maxlen=hull_len + hull_sqrt + 5)
        self._hull_history: deque[float] = deque(maxlen=3)
        self._spikes: deque[float] = deque(maxlen=int(config.vol_length))
        self._swing_highs: deque[float] = deque(maxlen=int(config.swing_length))
        self._swing_lows: deque[float] = deque(maxlen=int(config.swing_length))
        self._q1_history: deque[float] = deque(maxlen=max(3, int(config.trigger_length) + 1))
        self._eot1 = EotFilter(lp_period=int(config.lp_period), k=float(config.k1))
        self._eot2 = EotFilter(lp_period=int(config.lp_period2), k=float(config.k2))
        self._atr = AverageTrueRange(14)
        self._prev_trigger: float | None = None
        self._prev_q4: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

        long_sig, short_sig = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and self._bracket_hit(long=True, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        elif is_short and self._bracket_hit(long=False, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            close = bar.close.as_double()
            self._enter(OrderSide.BUY, close)
            self._set_brackets(long=True, close=close, high=high, low=low)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            close = bar.close.as_double()
            self._enter(OrderSide.SELL, close)
            self._set_brackets(long=False, close=close, high=high, low=low)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        spike = close - open_price
        self._spikes.append(spike)
        self._swing_highs.append(high)
        self._swing_lows.append(low)
        self._closes.append(close)
        self._atr.handle_bar(bar)

        q1 = self._eot1.update(close)
        q4 = self._eot2.update(close)
        self._q1_history.append(q1)
        trigger = (
            sum(self._q1_history) / len(self._q1_history)
            if len(self._q1_history) >= int(self.config.trigger_length)
            else None
        )

        hull = hma_last(self._closes, self._hull_len)
        if hull is not None:
            self._hull_history.append(hull)

        long_sig = short_sig = False
        if (
            trade
            and trigger is not None
            and len(self._hull_history) >= 3
            and len(self._spikes) == self._spikes.maxlen
            and self._atr.initialized
            and self._prev_trigger is not None
            and self._prev_q4 is not None
        ):
            mhull = self._hull_history[-1]
            shull = self._hull_history[-3]
            x = population_stdev(list(self._spikes))
            y = -x
            boom_long = self._prev_trigger <= self._prev_q4 and trigger > q4
            boom_short = self._prev_trigger >= self._prev_q4 and trigger < q4
            hull_long = mhull > shull and close > mhull
            hull_short = mhull < shull and close < mhull
            vol_long = spike > x
            vol_short = spike < y
            long_sig = boom_long and hull_long and vol_long
            short_sig = boom_short and hull_short and vol_short

        if trigger is not None:
            self._prev_trigger = trigger
        self._prev_q4 = q4
        return long_sig, short_sig

    def _set_brackets(self, *, long: bool, close: float, high: float, low: float) -> None:
        assert self._atr.initialized
        atr = float(self._atr.value)
        swing_low = min(self._swing_lows) if self._swing_lows else low
        swing_high = max(self._swing_highs) if self._swing_highs else high
        if long:
            stop_level = min(close - atr, swing_low)
            stop_pct = abs((1.0 - (stop_level / close)) * 100.0)
            tp_pct = stop_pct * float(self.config.profit_factor)
            self._stop_price = stop_level
            self._take_profit_price = close + close * (tp_pct / 100.0)
        else:
            stop_level = max(close + atr, swing_high)
            stop_pct = abs((1.0 - (stop_level / close)) * 100.0)
            tp_pct = stop_pct * float(self.config.profit_factor)
            self._stop_price = stop_level
            self._take_profit_price = close - close * (tp_pct / 100.0)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="boom-hunter-hull-vol-breakout",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="boom-hunter-hull-vol-breakout",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._hull_history.clear()
        self._spikes.clear()
        self._swing_highs.clear()
        self._swing_lows.clear()
        self._q1_history.clear()
        self._eot1.reset()
        self._eot2.reset()
        self._atr.reset()
        self._prev_trigger = None
        self._prev_q4 = None
        self._clear_brackets()
