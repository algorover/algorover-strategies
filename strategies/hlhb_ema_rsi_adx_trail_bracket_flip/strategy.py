from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hlhb-ema-rsi-adx-trail-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_dayofweek(dt: datetime) -> int:
    weekday = dt.weekday()
    return weekday + 2 if weekday < 6 else 1


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _DmiAdx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class HlhbEmaRsiAdxTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 5
    ema_slow_length: PositiveInt = 10
    rsi_length: PositiveInt = 10
    rsi_midline: PositiveFloat = 50.0
    adx_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    adx_min: PositiveFloat = 25.0
    use_adx_filter: bool = True
    take_profit_pct: PositiveFloat = 4.0
    trail_stop_pct: PositiveFloat = 1.5
    friday_close_hour: PositiveInt = 16
    friday_close_minute: int = 0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HlhbEmaRsiAdxTrailBracketFlip(Strategy):
    """HLHB EMA/RSI/ADX trend catcher with trail bracket flip.

    FMZ index 4654 (捕捉小趋势的高低均线交叉策略HLHB-Trend-Catcher-Strategy.md).
    Long on fast EMA crossing above slow EMA with RSI crossing above 50 and ADX
    filter; short on bearish EMA cross with RSI crossing below 50. Percent trail
    stop and take-profit replace Pine forex pip targets (150/400 pips → 1.5%/4%).
    Flat all positions on Friday after the configured UTC hour. Source
    ``basePeriod: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and opens the new side (arming its brackets) only once
    ``on_position_closed`` proves the account flat with no pending orders. The
    existing percent trail stop (initially fixed from entry, ratcheting only in the
    trade's favour) and take-profit are kept as the loss exit; a hit or the Friday
    close cancels orders and latches reduce-only closes until actually flat, with no
    entry on that path. After a restart without recorded brackets they are rebuilt
    from the actual average fill.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart bracket rebuild.
    """

    def __init__(self, config: HlhbEmaRsiAdxTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.trail_stop_pct < 100.0 or not 0.0 < config.take_profit_pct < 100.0:
            raise ValueError("trail_stop_pct and take_profit_pct must be in (0, 100)")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._adx = _DmiAdx(int(config.adx_length), int(config.adx_smoothing))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_rsi: float | None = None
        self._trail_stop = 0.0
        self._take_profit = 0.0
        self._max_high = 0.0
        self._min_low = 0.0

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._friday_close(bar):
            # Source skips indicator updates on Friday-close bars; keep that order.
            if in_position or self._exit_pending:
                self._clear_brackets()
                self._latch_exit(in_position)
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        if in_position and not self._exit_pending and self._trail_stop <= 0.0:
            # Restart without recorded brackets: rebuild from the actual average fill.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                self._arm_brackets(entry=average, high=average, low=average, is_long=is_long)
        hit = False
        if in_position and not self._exit_pending:
            self._refresh_trail(high=high, low=low, is_long=is_long)
            hit = self._bracket_hit(long=is_long, high=high, low=low)
        if self._exit_pending or hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or long_sig == short_sig:
            return
        close = bar.close.as_double()
        side = OrderSide.BUY if long_sig else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, high, low)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, high, low)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None or self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*deferred)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _average_fill(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _friday_close(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if _pine_dayofweek(dt) != 6:
            return False
        hour = int(self.config.friday_close_hour)
        minute = int(self.config.friday_close_minute)
        if dt.hour > hour:
            return True
        return dt.hour == hour and dt.minute >= minute

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        prev_rsi = self._prev_rsi
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._adx.update(high, low, close)
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._adx.initialized
            and prev_fast is not None
            and prev_slow is not None
            and prev_rsi is not None
        ):
            if self._ema_fast.initialized and self._ema_slow.initialized and self._rsi.initialized:
                self._prev_fast = float(self._ema_fast.value)
                self._prev_slow = float(self._ema_slow.value)
                self._prev_rsi = float(self._rsi.value) * 100.0
            return False, False
        fast_val = float(self._ema_fast.value)
        slow_val = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value) * 100.0
        mid = float(self.config.rsi_midline)
        adx_ok = (not self.config.use_adx_filter) or self._adx.adx >= float(self.config.adx_min)
        long_sig = (
            _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
            and _crossed_over(prev_rsi, mid, rsi_val, mid)
            and adx_ok
        )
        short_sig = (
            _crossed_under(prev_fast, prev_slow, fast_val, slow_val)
            and _crossed_under(prev_rsi, mid, rsi_val, mid)
            and adx_ok
        )
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        self._prev_rsi = rsi_val
        return long_sig, short_sig

    def _arm_brackets(self, *, entry: float, high: float, low: float, is_long: bool) -> None:
        tp_frac = float(self.config.take_profit_pct) / 100.0
        trail_frac = float(self.config.trail_stop_pct) / 100.0
        if is_long:
            self._take_profit = entry * (1.0 + tp_frac)
            self._max_high = max(high, entry)
            self._trail_stop = max(entry * (1.0 - trail_frac), self._max_high * (1.0 - trail_frac))
        else:
            self._take_profit = entry * (1.0 - tp_frac)
            self._min_low = min(low, entry)
            self._trail_stop = min(entry * (1.0 + trail_frac), self._min_low * (1.0 + trail_frac))

    def _refresh_trail(self, *, high: float, low: float, is_long: bool) -> None:
        trail_frac = float(self.config.trail_stop_pct) / 100.0
        if is_long:
            self._max_high = max(self._max_high, high)
            self._trail_stop = max(self._trail_stop, self._max_high * (1.0 - trail_frac))
        else:
            self._min_low = min(self._min_low, low)
            self._trail_stop = min(self._trail_stop, self._min_low * (1.0 + trail_frac))

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._trail_stop <= 0.0 or self._take_profit <= 0.0:
            return False
        if long:
            return low <= self._trail_stop or high >= self._take_profit
        return high >= self._trail_stop or low <= self._take_profit

    def _clear_brackets(self) -> None:
        self._trail_stop = 0.0
        self._take_profit = 0.0
        self._max_high = 0.0
        self._min_low = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, high: float, low: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._arm_brackets(entry=price, high=high, low=low, is_long=side == OrderSide.BUY)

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
        self._prev_fast = self._prev_slow = self._prev_rsi = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
