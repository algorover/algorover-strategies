from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _barssince(condition: bool, prev_age: int) -> int:
    return 0 if condition else prev_age + 1


class _CoralTrend:
    def __init__(self, *, smooth: int, constant_d: float) -> None:
        di = (smooth - 1.0) / 2.0 + 1.0
        self._c1 = 2.0 / (di + 1.0)
        self._c2 = 1.0 - self._c1
        cd = constant_d
        cd3 = cd * cd * cd
        self._c3 = 3.0 * (cd * cd + cd3)
        self._c4 = -3.0 * (2.0 * cd * cd + cd + cd3)
        self._c5 = 3.0 * cd + 1.0 + cd3 + 3.0 * cd * cd
        self._cd3 = cd3
        self._i1: float | None = None
        self._i2: float | None = None
        self._i3: float | None = None
        self._i4: float | None = None
        self._i5: float | None = None
        self._i6: float | None = None
        self.value: float | None = None
        self.prev: float | None = None

    def update(self, close: float) -> None:
        self.prev = self.value
        i1_prev = self._i1 if self._i1 is not None else close
        i2_prev = self._i2 if self._i2 is not None else i1_prev
        i3_prev = self._i3 if self._i3 is not None else i2_prev
        i4_prev = self._i4 if self._i4 is not None else i3_prev
        i5_prev = self._i5 if self._i5 is not None else i4_prev
        i6_prev = self._i6 if self._i6 is not None else i5_prev
        self._i1 = self._c1 * close + self._c2 * i1_prev
        self._i2 = self._c1 * self._i1 + self._c2 * i2_prev
        self._i3 = self._c1 * self._i2 + self._c2 * i3_prev
        self._i4 = self._c1 * self._i3 + self._c2 * i4_prev
        self._i5 = self._c1 * self._i4 + self._c2 * i5_prev
        self._i6 = self._c1 * self._i5 + self._c2 * i6_prev
        self.value = -self._cd3 * self._i6 + self._c3 * self._i5 + self._c4 * self._i4 + self._c5 * self._i3

    def reset(self) -> None:
        self._i1 = self._i2 = self._i3 = self._i4 = self._i5 = self._i6 = None
        self.value = self.prev = None


class _PineAdxDi:
    """ADX/DI block from FMZ 3198 (Wilder-smoothed DM/TR, SMA on DX)."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._sm_tr = 0.0
        self._sm_plus = 0.0
        self._sm_minus = 0.0
        self._dx_hist: deque[float] = deque(maxlen=length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self.prev_adx = 0.0
        self.di_plus = 0.0
        self.di_minus = 0.0
        self._ready = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        if self._ready:
            self._sm_tr = self._sm_tr - self._sm_tr / self.length + tr
            self._sm_plus = self._sm_plus - self._sm_plus / self.length + plus_dm
            self._sm_minus = self._sm_minus - self._sm_minus / self.length + minus_dm
        else:
            self._sm_tr += tr
            self._sm_plus += plus_dm
            self._sm_minus += minus_dm
            if self._sm_tr <= 0.0:
                self._prev_high, self._prev_low, self._prev_close = high, low, close
                return
            self._ready = True
        self.di_plus = 0.0 if self._sm_tr == 0.0 else 100.0 * self._sm_plus / self._sm_tr
        self.di_minus = 0.0 if self._sm_tr == 0.0 else 100.0 * self._sm_minus / self._sm_tr
        denom = self.di_plus + self.di_minus
        dx = 0.0 if denom == 0.0 else abs(self.di_plus - self.di_minus) / denom * 100.0
        self._dx_hist.append(dx)
        self.prev_adx = self.adx
        if len(self._dx_hist) >= self.length:
            self.adx = sum(self._dx_hist) / self.length
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    @property
    def initialized(self) -> bool:
        return len(self._dx_hist) >= self.length

    def reset(self) -> None:
        self._sm_tr = self._sm_plus = self._sm_minus = 0.0
        self._dx_hist.clear()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = self.prev_adx = 0.0
        self.di_plus = self.di_minus = 0.0
        self._ready = False


class CoralTrendPullbackAdxConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    coral_smooth: PositiveInt = 25
    coral_constant_d: PositiveFloat = 0.4
    adx_length: PositiveInt = 14
    adx_midline: PositiveInt = 20
    local_hl_lookback: PositiveInt = 5
    risk_reward: PositiveFloat = 1.5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    # Single open target; its notional consumes 30% of current equity at 1x.
    max_total_exposure_fraction: PositiveFloat = 0.63
    warmup_days: PositiveInt = 30


class CoralTrendPullbackAdx(Strategy):
    """Coral Trend pullback entries with ADX/DI confirmation and swing brackets.

    FMZ index 3198 (Coral-Trend-Pullback-Strategy.md). Default confirmation is ADX
    and DI. Long/short entries require Coral color, validated pullback, re-breakout,
    and ADX rising above midline with DI ordering. Exits use local swing stop and
    R:R take-profit. Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-08-13: Coral color flip uses ``crossover(bfr, bfr[1])`` (prior bar
    not already rising), not every bullish bar.
    """

    def __init__(self, config: CoralTrendPullbackAdxConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed the measured exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._coral = _CoralTrend(smooth=int(config.coral_smooth), constant_d=float(config.coral_constant_d))
        self._adx = _PineAdxDi(int(config.adx_length))
        lb = int(config.local_hl_lookback)
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._prev_close: float | None = None
        self._prev_bfr: float | None = None
        self._prev2_bfr: float | None = None
        self._since_bull_cross = 10_000
        self._since_bear_cross = 10_000
        self._since_full_above = 10_000
        self._since_full_below = 10_000
        self._since_bull_pullback = 10_000
        self._since_bear_pullback = 10_000
        self._since_bull_flip = 10_000
        self._since_bear_flip = 10_000
        self._prev_since_bull_cross = 10_000
        self._prev_since_bear_cross = 10_000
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snap = self._update(bar)
        if snap is None or self._has_pending():
            return
        high = snap["high"]
        low = snap["low"]
        close = snap["close"]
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
        go_long = self._go_long(snap)
        go_short = self._go_short(snap)
        if go_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
            self._set_brackets(long=True, entry=close, snap=snap)
        elif go_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)
            self._set_brackets(long=False, entry=close, snap=snap)

    def _go_long(self, snap: dict) -> bool:
        return (
            snap["bullish"]
            and snap["pre_pullback_bull"]
            and snap["pullback_valid_bull"]
            and snap["entry_breakout_long"]
            and snap["long_confirmed"]
        )

    def _go_short(self, snap: dict) -> bool:
        return (
            snap["bearish"]
            and snap["pre_pullback_bear"]
            and snap["pullback_valid_bear"]
            and snap["entry_breakout_short"]
            and snap["short_confirmed"]
        )

    def _update(self, bar: Bar) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._coral.update(close)
        self._adx.update(high, low, close)
        self._highs.append(high)
        self._lows.append(low)
        bfr = self._coral.value
        prev_bfr = self._prev_bfr if self._prev_bfr is not None else bfr
        prev_close = self._prev_close
        if bfr is None or prev_close is None or prev_bfr is None:
            self._prev_close = close
            self._prev_bfr = bfr
            return None
        bullish = bfr > prev_bfr
        bearish = bfr < prev_bfr
        cross_up = prev_close <= prev_bfr and close > bfr
        cross_down = prev_close >= prev_bfr and close < bfr
        cross_under_close = prev_close >= prev_bfr and close < bfr
        cross_over_close = prev_close <= prev_bfr and close > bfr
        full_above = low > bfr and high > bfr
        full_below = low < bfr and high < bfr
        prev2_bfr = self._prev2_bfr
        coral_cross_up = (
            prev_bfr is not None
            and prev2_bfr is not None
            and bfr > prev_bfr
            and prev_bfr <= prev2_bfr
        )
        coral_cross_down = (
            prev_bfr is not None
            and prev2_bfr is not None
            and bfr < prev_bfr
            and prev_bfr >= prev2_bfr
        )
        self._prev_since_bull_cross = self._since_bull_cross
        self._prev_since_bear_cross = self._since_bear_cross
        self._since_bull_cross = _barssince(cross_up, self._since_bull_cross)
        self._since_bear_cross = _barssince(cross_down, self._since_bear_cross)
        self._since_full_above = _barssince(full_above, self._since_full_above)
        self._since_full_below = _barssince(full_below, self._since_full_below)
        if bullish:
            self._since_bull_pullback = _barssince(cross_under_close, self._since_bull_pullback)
            self._since_bull_flip = _barssince(coral_cross_up, self._since_bull_flip)
        if bearish:
            self._since_bear_pullback = _barssince(cross_over_close, self._since_bear_pullback)
            self._since_bear_flip = _barssince(coral_cross_down, self._since_bear_flip)
        pre_pullback_bull = self._since_full_above < self._prev_since_bull_cross
        pre_pullback_bear = self._since_full_below < self._prev_since_bear_cross
        pullback_valid_bull = self._since_bull_pullback < self._since_bull_flip
        pullback_valid_bear = self._since_bear_pullback < self._since_bear_flip
        entry_breakout_long = bullish and cross_up
        entry_breakout_short = bearish and cross_down
        long_confirmed = (
            self._adx.initialized
            and self._adx.di_plus > self._adx.di_minus
            and self._adx.adx > float(self.config.adx_midline)
            and self._adx.adx > self._adx.prev_adx
        )
        short_confirmed = (
            self._adx.initialized
            and self._adx.di_minus > self._adx.di_plus
            and self._adx.adx > float(self.config.adx_midline)
            and self._adx.adx > self._adx.prev_adx
        )
        local_low = min(self._lows) if self._lows else low
        local_high = max(self._highs) if self._highs else high
        snap = {
            "high": high,
            "low": low,
            "close": close,
            "bullish": bullish,
            "bearish": bearish,
            "pre_pullback_bull": pre_pullback_bull,
            "pre_pullback_bear": pre_pullback_bear,
            "pullback_valid_bull": pullback_valid_bull,
            "pullback_valid_bear": pullback_valid_bear,
            "entry_breakout_long": entry_breakout_long,
            "entry_breakout_short": entry_breakout_short,
            "long_confirmed": long_confirmed,
            "short_confirmed": short_confirmed,
            "local_low": local_low,
            "local_high": local_high,
        }
        self._prev2_bfr = prev_bfr
        self._prev_close = close
        self._prev_bfr = bfr
        return snap

    def _set_brackets(self, *, long: bool, entry: float, snap: dict) -> None:
        rr = float(self.config.risk_reward)
        if long:
            sl = snap["local_low"]
            risk = max(entry - sl, entry * 1e-6)
            self._stop_price = sl
            self._take_profit_price = entry + rr * risk
        else:
            sl = snap["local_high"]
            risk = max(sl - entry, entry * 1e-6)
            self._stop_price = sl
            self._take_profit_price = entry - rr * risk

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
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
                strategy_slug="coral-trend-pullback-adx", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="coral-trend-pullback-adx", instrument_id=str(self.config.instrument_id),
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

    def on_reset(self) -> None:
        self._coral.reset()
        self._adx.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_bfr = None
        self._prev2_bfr = None
        self._since_bull_cross = 10_000
        self._since_bear_cross = 10_000
        self._since_full_above = 10_000
        self._since_full_below = 10_000
        self._since_bull_pullback = 10_000
        self._since_bear_pullback = 10_000
        self._since_bull_flip = 10_000
        self._since_bear_flip = 10_000
        self._prev_since_bull_cross = 10_000
        self._prev_since_bear_cross = 10_000
        self._clear_brackets()
