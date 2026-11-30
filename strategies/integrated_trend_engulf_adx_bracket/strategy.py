from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "integrated-trend-engulf-adx-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class IntegratedTrendEngulfAdxBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 2
    ema_slow_length: PositiveInt = 7
    rsi_length: PositiveInt = 2
    adx_length: PositiveInt = 2
    adx_threshold: PositiveFloat = 20.0
    atr_length: PositiveInt = 2
    rr_ratio: PositiveFloat = 2.0
    trail_atr_mult: PositiveFloat = 1.5
    volume_avg_length: PositiveInt = 2
    volume_multiplier: PositiveFloat = 1.5
    range_length: PositiveInt = 1
    micro_ema_fast: PositiveInt = 2
    micro_ema_slow: PositiveInt = 2
    session_start_utc: PositiveInt = 7
    session_end_utc: PositiveInt = 16
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class IntegratedTrendEngulfAdxBracket(Strategy):
    """Multi-indicator trend consensus with engulfing filter and ATR brackets.

    FMZ index 3940 (Multi-Indicator-Integrated-Trend-Following-Trading-Strategy.md).
    Long when EMA stack, RSI, OBV, ADX, engulfing, aiStrength, session, volume and
    pattern filters align; short is symmetric. ATR stop/limit at entry with trailing
    refresh. Source ``period: 2m`` unsupported → ``1-HOUR-LAST-EXTERNAL``; bar-count
    lengths scaled ``×2/60`` (50→2, 200→7, 14→2, 20→2/1, 5/21→2).
    Session UTC+7 14–23 mapped to UTC 07–16.
    Changelog 2026-08-18: sideway ``range_length`` rescaled to 1; ADX divergence added
    to pattern gate per Pine ``adxBullishDiv``/``adxBearishDiv``.

    Managed runtime contract (V3): openings are sized only by the shared
    capital-fraction decision with the Runtime exposure snapshot. An opposite
    signal closes reduce-only first and opens the new side in
    ``on_position_closed`` once flat with no pending orders (dropped at the next
    bar). The source ATR stop/limit with trailing refresh is kept as the loss
    exit; a hit cancels orders and latches reduce-only closes until actually flat
    with nothing pending, with no entry on that path. After a restart an open
    position without bracket state gets it rebuilt from the average entry price
    and current ATR, or is closed through the latch when ATR is unavailable.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, exit latch and restart bracket rebuild.
    """

    def __init__(self, config: IntegratedTrendEngulfAdxBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._micro_fast = ExponentialMovingAverage(int(config.micro_ema_fast))
        self._micro_slow = ExponentialMovingAverage(int(config.micro_ema_slow))
        self._atr_vals: deque[float] = deque(maxlen=int(config.atr_length) + 2)
        self._volume_sma = SimpleMovingAverage(int(config.volume_avg_length))
        self._range_highs: deque[float] = deque(maxlen=int(config.range_length))
        self._range_lows: deque[float] = deque(maxlen=int(config.range_length))
        self._rsi_hist: deque[float] = deque(maxlen=int(config.rsi_length) + 4)
        self._obv = 0.0
        self._prev_obv = 0.0
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_open: float | None = None
        self._prev2_high: float | None = None
        self._prev2_low: float | None = None
        self._prev2_rsi: float | None = None
        self._prev_rsi: float | None = None
        self._prev2_adx: float | None = None
        self._prev_adx: float | None = None
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_micro_fast: float | None = None
        self._prev_micro_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_anchor = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            if in_position and self._stop_price <= 0.0:
                self._latch_exit(in_position)  # no bracket and no ATR yet: do not hold unprotected
            return
        long_cond, short_cond, close, high, low, atr = signals

        if in_position:
            if self._stop_price <= 0.0 and not self._rebuild_brackets(atr, long=is_long):
                exit_hit = True
            else:
                self._refresh_trail(close, atr, is_long=is_long)
                exit_hit = self._bracket_hit(high, low, is_long=is_long)
            if exit_hit:
                self._latch_exit(in_position)
                return

        if long_cond and not is_long:
            side = OrderSide.BUY
        elif short_cond and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, atr)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, atr)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _rebuild_brackets(self, atr: float, *, long: bool) -> bool:
        """Rebuild the ATR bracket from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or atr <= 0.0:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._set_brackets(entry, atr, long=long)
        return self._stop_price > 0.0

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _rsi_value(self) -> float | None:
        if len(self._rsi_hist) < int(self.config.rsi_length):
            return None
        window = list(self._rsi_hist)[-int(self.config.rsi_length):]
        gains = 0.0
        losses = 0.0
        for i in range(1, len(window)):
            change = window[i] - window[i - 1]
            gains += max(change, 0.0)
            losses += max(-change, 0.0)
        if losses == 0.0:
            return 100.0
        if gains == 0.0:
            return 0.0
        rs = gains / losses
        return 100.0 - 100.0 / (1.0 + rs)

    def _atr(self) -> float:
        if not self._atr_vals:
            return 0.0
        return sum(self._atr_vals) / len(self._atr_vals)

    def _adx(self, high: float, low: float, close: float) -> float | None:
        prev_close = self._prev_close
        prev_high = self._prev_high
        prev_low = self._prev_low
        if prev_close is None or prev_high is None or prev_low is None:
            return None
        up = high - prev_high
        down = prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        period = int(self.config.adx_length)
        self._tr_rma = _rma_step(self._tr_rma, tr, period)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, period)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, period)
        if self._tr_rma is None or self._tr_rma == 0.0:
            return None
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        self._adx_rma = _rma_step(self._adx_rma, dx, period)
        return self._adx_rma

    def _in_session(self, ts_event: int) -> bool:
        hour = datetime.fromtimestamp(ts_event / 1e9, tz=timezone.utc).hour
        return int(self.config.session_start_utc) <= hour <= int(self.config.session_end_utc)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        prev_close = self._prev_close
        prev_open = self._prev_open
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev2_high = self._prev2_high
        prev2_low = self._prev2_low
        prev_rsi = self._prev_rsi
        prev2_rsi = self._prev2_rsi
        prev_micro_fast = self._prev_micro_fast
        prev_micro_slow = self._prev_micro_slow
        prev2_adx = self._prev2_adx
        prev_adx = self._prev_adx

        self._rsi_hist.append(close)
        rsi = self._rsi_value()
        if rsi is None:
            self._stash_bar(open_, high, low, close, volume)
            return None

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._micro_fast.update_raw(close)
        self._micro_slow.update_raw(close)
        self._volume_sma.update_raw(volume)
        self._range_highs.append(high)
        self._range_lows.append(low)

        if prev_close is not None:
            if close > prev_close:
                self._obv += volume
            elif close < prev_close:
                self._obv -= volume
        obv_trend = self._obv > self._prev_obv
        self._prev_obv = self._obv

        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._micro_fast.initialized
            and self._micro_slow.initialized
            and self._volume_sma.initialized
            and len(self._range_highs) == self._range_highs.maxlen
        ):
            self._stash_bar(open_, high, low, close, volume, rsi)
            return None

        adx = self._adx(high, low, close)
        if adx is None:
            self._stash_bar(open_, high, low, close, volume, rsi)
            return None

        if prev_close is not None:
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            self._atr_vals.append(tr)
        atr = self._atr()

        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        micro_fast = float(self._micro_fast.value)
        micro_slow = float(self._micro_slow.value)
        high_vol = volume > float(self._volume_sma.value) * float(self.config.volume_multiplier)
        rng = max(self._range_highs) - min(self._range_lows)
        rng_ratio = rng / close if close else 0.0
        sideway = rng_ratio < 0.003 and adx < float(self.config.adx_threshold) and 45.0 < rsi < 55.0

        bullish_engulf = (
            prev_open is not None
            and prev_close is not None
            and prev_close < prev_open
            and close > open_
            and close > prev_open
            and open_ < prev_close
        )
        bearish_engulf = (
            prev_open is not None
            and prev_close is not None
            and prev_close > prev_open
            and close < open_
            and close < prev_open
            and open_ > prev_close
        )
        doji = abs(open_ - close) <= (high - low) * 0.1
        pin_bar = (
            (high - max(open_, close)) > 2.0 * abs(open_ - close)
            and (min(open_, close) - low) < (high - low) * 0.25
        )

        ai_long = 0
        ai_long += 1 if ema_fast > ema_slow else 0
        ai_long += 1 if obv_trend else 0
        ai_long += 1 if adx > float(self.config.adx_threshold) else 0
        ai_long += 1 if bullish_engulf else 0
        if prev_micro_fast is not None and prev_micro_slow is not None:
            ai_long += 1 if _crossed_over(prev_micro_fast, prev_micro_slow, micro_fast, micro_slow) else 0

        ai_short = 0
        ai_short += 1 if ema_fast < ema_slow else 0
        ai_short += 1 if not obv_trend else 0
        ai_short += 1 if adx > float(self.config.adx_threshold) else 0
        ai_short += 1 if bearish_engulf else 0
        if prev_micro_fast is not None and prev_micro_slow is not None:
            ai_short += 1 if _crossed_under(prev_micro_fast, prev_micro_slow, micro_fast, micro_slow) else 0

        long_div = (
            prev_high is not None
            and prev2_high is not None
            and prev_rsi is not None
            and prev2_rsi is not None
            and high > prev_high
            and prev_high > prev2_high
            and rsi < prev_rsi
            and prev_rsi > prev2_rsi
        )
        short_div = (
            prev_low is not None
            and prev2_low is not None
            and prev_rsi is not None
            and prev2_rsi is not None
            and low < prev_low
            and prev_low < prev2_low
            and rsi > prev_rsi
            and prev_rsi < prev2_rsi
        )
        adx_bullish_div = (
            prev_low is not None
            and prev2_low is not None
            and adx is not None
            and prev_adx is not None
            and prev2_adx is not None
            and low < prev_low
            and prev_low < prev2_low
            and adx > prev_adx
            and prev_adx < prev2_adx
        )
        adx_bearish_div = (
            prev_high is not None
            and prev2_high is not None
            and adx is not None
            and prev_adx is not None
            and prev2_adx is not None
            and high > prev_high
            and prev_high > prev2_high
            and adx < prev_adx
            and prev_adx > prev2_adx
        )

        in_session = self._in_session(bar.ts_event)
        trend_up = ema_fast > ema_slow
        trend_dn = ema_fast < ema_slow
        pattern_long = pin_bar or doji or long_div or adx_bullish_div
        pattern_short = pin_bar or doji or short_div or adx_bearish_div

        long_cond = (
            trade
            and trend_up
            and rsi > 50.0
            and obv_trend
            and adx > float(self.config.adx_threshold)
            and bullish_engulf
            and ai_long >= 4
            and in_session
            and not sideway
            and high_vol
            and pattern_long
        )
        short_cond = (
            trade
            and trend_dn
            and rsi < 50.0
            and not obv_trend
            and adx > float(self.config.adx_threshold)
            and bearish_engulf
            and ai_short >= 4
            and in_session
            and not sideway
            and high_vol
            and pattern_short
        )

        self._stash_bar(open_, high, low, close, volume, rsi, micro_fast, micro_slow, adx)
        if not trade:
            return False, False, close, high, low, atr
        return long_cond, short_cond, close, high, low, atr

    def _stash_bar(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        rsi: float | None = None,
        micro_fast: float | None = None,
        micro_slow: float | None = None,
        adx: float | None = None,
    ) -> None:
        if rsi is not None:
            self._prev2_rsi = self._prev_rsi
            self._prev_rsi = rsi
        if adx is not None:
            self._prev2_adx = self._prev_adx
            self._prev_adx = adx
        self._prev2_high = self._prev_high
        self._prev2_low = self._prev_low
        self._prev_open = open_
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if micro_fast is not None:
            self._prev_micro_fast = micro_fast
        if micro_slow is not None:
            self._prev_micro_slow = micro_slow

    def _set_brackets(self, close: float, atr: float, *, long: bool) -> None:
        rr = float(self.config.rr_ratio)
        if long:
            self._stop_price = close - atr
            self._take_profit_price = close + atr * rr
            self._trail_anchor = close
        else:
            self._stop_price = close + atr
            self._take_profit_price = close - atr * rr
            self._trail_anchor = close

    def _refresh_trail(self, close: float, atr: float, *, is_long: bool) -> None:
        offset = atr * float(self.config.trail_atr_mult)
        if is_long:
            if close > self._trail_anchor:
                self._trail_anchor = close
            trail_stop = self._trail_anchor - offset
            self._stop_price = max(self._stop_price, trail_stop)
        else:
            if close < self._trail_anchor:
                self._trail_anchor = close
            trail_stop = self._trail_anchor + offset
            self._stop_price = min(self._stop_price, trail_stop)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_anchor = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self._set_brackets(price, atr, long=side == OrderSide.BUY)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
