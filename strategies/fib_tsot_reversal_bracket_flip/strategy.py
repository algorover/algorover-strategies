from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fib-tsot-reversal-bracket-flip"


def percentile_nearest_rank(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    rank = int((percentage / 100.0) * len(ordered) + 0.999999)
    rank = max(1, min(rank, len(ordered)))
    return ordered[rank - 1]


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value


class FibTsotReversalBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sensitivity: PositiveFloat = 18.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 3.5
    risk_reward_ratio: PositiveFloat = 2.0
    use_partial_tp: bool = True
    allow_reverse: bool = True
    break_even_pct: PositiveFloat = 0.2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 200


class FibTsotReversalBracketFlip(Strategy):
    """Fibonacci midline reversal with TSOT strength and ATR partial brackets.

    FMZ index 4693 (Fibonacci-Trend-Reversal-Strategy.md). Range fibs from
    ``highest/lowest(sensitivity×10)``; long when close is above 50% and 23.6%
    fib with bullish TSOT percentile stack; short below 50% and 78.6% with bearish
    TSOT. ATR×3.5 stop, 2R partial take-profit (50% at half target), optional
    reversal on opposite signal. Source backtest ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL`` (marketing copy mentions 5m; executable header wins).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The ATR stop
    is enforced even when ``use_partial_tp`` is off; the 50% partial take-profit
    reduces the actual position reduce-only. Full exits (stop, second target,
    break-even) cancel orders and latch reduce-only closes until actually flat
    with nothing pending, with no entry on that bar. A reversal closes reduce-only
    first and opens only once flat with no working orders. After a restart
    without bracket state the ATR brackets are rebuilt from the actual average
    fill; without a fill price or ATR the position is closed.
    """

    TSOT_LENGTHS = (13, 21, 34, 55, 89, 144)

    def __init__(self, config: FibTsotReversalBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier must be >= 0.1")
        if not 0.0 < config.break_even_pct < 100.0:
            raise ValueError("break_even_pct must be in (0, 100)")
        self._pending_reversal: tuple[int, float, float, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.sensitivity * 10)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._high_hist: dict[int, deque[float]] = {n: deque(maxlen=n) for n in self.TSOT_LENGTHS}
        self._low_hist: dict[int, deque[float]] = {n: deque(maxlen=n) for n in self.TSOT_LENGTHS}
        self._atr_rma = _WilderRma(int(config.atr_length))
        self._prev_close: float | None = None
        self._is_long_trend = False
        self._is_short_trend = False
        self._in_long = False
        self._in_short = False
        self._first_tp_hit = False
        self._entry_price = 0.0
        self._entry_qty = 0.0
        self._sl_price = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._break_even = 0.0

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        exit_now = self._exit_pending
        if not exit_now and in_position:
            exit_now = not self._ensure_brackets(is_long) or self._manage_partial(high, low)
        elif not in_position and (self._in_long or self._in_short):
            self._reset_position()
        if exit_now:
            self._advance(bar, trade=True)  # keep indicator and trend state in step
            self._reset_position()
            self._run_exit_latch(in_position)
            return

        state = self._advance(bar, trade=True)
        if state is None:
            return
        can_long, can_short = state

        if self.config.allow_reverse:
            if is_long and can_short:
                self._reverse(-1, close, low, high)
                return
            if is_short and can_long:
                self._reverse(1, close, low, high)
                return

        if can_long and not in_position:
            self._open(1, close, low, high)
        elif can_short and not in_position:
            self._open(-1, close, low, high)

    def _open(self, direction: int, close: float, low: float, high: float) -> None:
        if direction == 1:
            self._open_long(close, low, high)
        else:
            self._open_short(close, low, high)

    def _reverse(self, direction: int, close: float, low: float, high: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._reset_position()
        self._pending_reversal = (direction, close, low, high)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _ensure_brackets(self, is_long: bool) -> bool:
        """Rebuild missing ATR brackets (e.g. after restart) from the actual average fill.

        Returns False when no stop can be derived, so the caller fails closed.
        """
        if self._entry_price > 0.0 and self._in_long == is_long and self._in_short != is_long:
            return True
        entry = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        atr = self._atr_rma.value
        if entry <= 0.0 or not atr:
            return False
        self._set_brackets(entry, entry, entry, atr, long=is_long)
        return True

    def _set_brackets(
        self, close: float, low: float, high: float, atr: float, *, long: bool,
    ) -> None:
        rr = float(self.config.risk_reward_ratio)
        self._entry_price = close
        self._first_tp_hit = False
        self._in_long = long
        self._in_short = not long
        if long:
            sl = low - atr * float(self.config.atr_multiplier)
            risk = close - sl
            self._sl_price = sl
            self._tp1 = close + (rr * risk) / 2.0
            self._tp2 = close + rr * risk
            self._break_even = close * (1.0 + float(self.config.break_even_pct) / 100.0)
        else:
            sl = high + atr * float(self.config.atr_multiplier)
            risk = sl - close
            self._sl_price = sl
            self._tp1 = close - (rr * risk) / 2.0
            self._tp2 = close - rr * risk
            self._break_even = close * (1.0 - float(self.config.break_even_pct) / 100.0)

    def _open_long(self, close: float, low: float, high: float) -> None:
        self._set_brackets(close, low, high, self._atr_rma.value or 0.0, long=True)
        if not self._enter(OrderSide.BUY, close):
            self._reset_position()

    def _open_short(self, close: float, low: float, high: float) -> None:
        self._set_brackets(close, low, high, self._atr_rma.value or 0.0, long=False)
        if not self._enter(OrderSide.SELL, close):
            self._reset_position()

    def _manage_partial(self, high: float, low: float) -> bool:
        """Apply the source partial take-profit; return True when a full exit is due.

        The ATR stop applies even when ``use_partial_tp`` is off.
        """
        if self._entry_price <= 0.0:
            return False
        partial = bool(self.config.use_partial_tp)
        if self._in_long:
            if partial and high >= self._tp1 and not self._first_tp_hit:
                self._partial_close(0.5)
                self._sl_price = self._break_even
                self._first_tp_hit = True
            elif partial and high >= self._tp2 and self._first_tp_hit:
                return True
            elif low <= self._sl_price and not self._first_tp_hit:
                return True
            elif low <= self._break_even and self._first_tp_hit:
                return True
        elif self._in_short:
            if partial and low <= self._tp1 and not self._first_tp_hit:
                self._partial_close(0.5)
                self._sl_price = self._break_even
                self._first_tp_hit = True
            elif partial and low <= self._tp2 and self._first_tp_hit:
                return True
            elif high >= self._sl_price and not self._first_tp_hit:
                return True
            elif high >= self._break_even and self._first_tp_hit:
                return True
        return False

    def _partial_close(self, fraction: float) -> None:
        """Reduce-only partial close of the actual open position."""
        if self.instrument is None:
            return
        open_qty = sum(float(p.quantity) for p in self._open_positions())
        if open_qty <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(open_qty * fraction, round_down=True)
        except ValueError:
            return
        if float(quantity) <= 0.0:
            return
        side = OrderSide.SELL if self._in_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _reset_position(self) -> None:
        self._in_long = False
        self._in_short = False
        self._first_tp_hit = False
        self._entry_price = 0.0
        self._entry_qty = 0.0

    def _tsot_direction(self) -> tuple[bool, bool]:
        highs = self._high_hist[144]
        lows = self._low_hist[144]
        if len(highs) < 144 or len(lows) < 144:
            return False, False
        highest_high = percentile_nearest_rank(list(highs), 75.0)
        lowest_low = percentile_nearest_rank(list(lows), 25.0)
        count_bull = count_bear = 0
        weak_bull = weak_bear = 0
        for length in (13, 21, 34, 55, 89):
            h = list(self._high_hist[length])
            l = list(self._low_hist[length])
            if len(h) < length or len(l) < length:
                return False, False
            p_h = percentile_nearest_rank(h, 75.0)
            p_l = percentile_nearest_rank(l, 25.0)
            count_bull += int(p_h > highest_high) + int(p_l > highest_high)
            count_bear += int(p_h < lowest_low) + int(p_l < lowest_low)
        for length in (13, 21, 34, 55, 89):
            l = list(self._low_hist[length])
            h = list(self._high_hist[length])
            p_l = percentile_nearest_rank(l, 25.0)
            p_h = percentile_nearest_rank(h, 75.0)
            weak_bull += int(lowest_low < p_l < highest_high)
            weak_bear += int(lowest_low < p_h < highest_high)
        bull_strength = 10.0 * (count_bull + 0.5 * weak_bull - 0.5 * weak_bear - count_bear)
        bear_strength = 10.0 * (count_bear + 0.5 * weak_bear - 0.5 * weak_bull - count_bull)
        trend = bull_strength - bear_strength
        return trend > 0.0, trend < 0.0

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._prev_close is not None:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            self._atr_rma.update(tr)
        self._prev_close = close
        lookback = int(self.config.sensitivity * 10)
        self._highs.append(high)
        self._lows.append(low)
        for length in self.TSOT_LENGTHS:
            self._high_hist[length].append(high)
            self._low_hist[length].append(low)
        if len(self._highs) < lookback or len(self._lows) < lookback:
            return None
        high_line = max(self._highs)
        low_line = min(self._lows)
        span = high_line - low_line
        fib_236 = high_line - span * 0.236
        fib_5 = high_line - span * 0.5
        fib_786 = high_line - span * 0.786
        tsot_bull, tsot_bear = self._tsot_direction()
        if not trade:
            return None
        can_long = close >= fib_5 and close >= fib_236 and not self._is_long_trend and tsot_bull
        can_short = close <= fib_5 and close <= fib_786 and not self._is_short_trend and tsot_bear
        if can_long:
            self._is_long_trend = True
            self._is_short_trend = False
        elif can_short:
            self._is_short_trend = True
            self._is_long_trend = False
        else:
            can_long = False
            can_short = False
        return can_long, can_short

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self._entry_qty = float(quantity)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        for dq in self._high_hist.values():
            dq.clear()
        for dq in self._low_hist.values():
            dq.clear()
        self._atr_rma.value = None
        self._atr_rma._pending.clear()
        self._prev_close = None
        self._is_long_trend = False
        self._is_short_trend = False
        self._reset_position()
        self._pending_reversal = None
        self._exit_pending = False
