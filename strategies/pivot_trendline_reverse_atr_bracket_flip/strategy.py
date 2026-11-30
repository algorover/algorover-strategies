from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-trendline-reverse-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _AsymPivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        ph = (
            highs[center]
            if highs[center] >= max(highs[:center] + highs[center + 1 :])
            else None
        )
        pl = (
            lows[center]
            if lows[center] <= min(lows[:center] + lows[center + 1 :])
            else None
        )
        return ph, pl

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class PivotTrendlineReverseAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left_bars: PositiveInt = 100
    pivot_right_bars: PositiveInt = 15
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 4.0
    take_profit_rr: PositiveFloat = 2.0
    reverse_trades: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotTrendlineReverseAtrBracketFlip(Strategy):
    """Pivot trendline breakout with reversed entries and ATR bracket exits.

    FMZ index 4610 (Trend-Line-Trading-Strategy.md). Executable Pine builds support/
    resistance lines from the last two pivot highs/lows (left=100, right=15), enters
    on close crossing trendlines with ``reverse=true`` (long on support break, short on
    resistance break), and attaches ATR-based stop/take-profit at entry
    (``i_SLType=ATR Stop``, mult=4, RR=2). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Trailing-stop branch omitted (``TS=false``).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens (and arms its bracket) only in ``on_position_closed`` once flat with nothing
    pending. The entry-frozen ATR stop is the loss exit; an entry is skipped when the ATR
    bracket cannot be computed. A position without a matching bracket (e.g. after a
    restart, where the entry ATR cannot be rebuilt from a preset distance) or without a
    strategy position record is closed. Bracket and unprotected exits cancel open orders
    and latch reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: PivotTrendlineReverseAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiple < 0.1:
            raise ValueError("atr_multiple must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._left = int(config.pivot_left_bars)
        self._right = int(config.pivot_right_bars)
        self._pivots = _AsymPivotTracker(self._left, self._right)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._bar_index = -1
        self._res_points: deque[tuple[int, float]] = deque(maxlen=2)
        self._sup_points: deque[tuple[int, float]] = deque(maxlen=2)
        self._res_y = 0.0
        self._sup_y = 0.0
        self._prev_close: float | None = None
        self._prev_res_y: float | None = None
        self._prev_sup_y: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None
        self._bracket_long = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, tuple[float, float]] | None = None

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
        long_break, short_break = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        unprotected = in_position and not self._bracket_matches(is_long)
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._check_bracket(bar, is_long, is_short):
            return
        if self._has_pending():
            return
        buy = long_break
        sell = short_break
        if self.config.reverse_trades:
            buy, sell = sell, buy
        close = bar.close.as_double()
        if buy:
            if is_short:
                self._flip(OrderSide.BUY, close, bar)
            elif not is_long:
                self._open(OrderSide.BUY, close, self._bracket_levels(OrderSide.BUY, close, bar))
        elif sell:
            if is_long:
                self._flip(OrderSide.SELL, close, bar)
            elif not is_short:
                self._open(OrderSide.SELL, close, self._bracket_levels(OrderSide.SELL, close, bar))

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool]:
        self._bar_index += 1
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = (bar.open.as_double() + high + low + close) / 4.0
        self._atr.update_raw(high, low, close)
        ph, pl = self._pivots.update(high, low)
        pivot_bar = self._bar_index - self._right
        if ph is not None:
            self._res_points.append((pivot_bar, ph))
        if pl is not None:
            self._sup_points.append((pivot_bar, pl))
        self._res_y = self._line_y(self._res_points, self._bar_index)
        self._sup_y = self._line_y(self._sup_points, self._bar_index)
        long_break = False
        short_break = False
        if (
            trade
            and self._prev_close is not None
            and self._prev_res_y is not None
            and self._prev_sup_y is not None
        ):
            long_break = _crossed_over(self._prev_close, self._prev_res_y, close, self._res_y)
            short_break = _crossed_under(self._prev_close, self._prev_sup_y, close, self._sup_y)
        self._prev_close = close
        self._prev_res_y = self._res_y
        self._prev_sup_y = self._sup_y
        if not trade:
            return False, False
        _ = ohlc4
        return long_break, short_break

    @staticmethod
    def _line_y(points: deque[tuple[int, float]], bar_index: int) -> float:
        if len(points) < 2:
            return points[-1][1] if points else 0.0
        (x1, y1), (x2, y2) = points[0], points[1]
        if x2 == x1:
            return y2
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        return slope * bar_index + intercept

    def _bracket_levels(self, side: OrderSide, price: float, bar: Bar) -> tuple[float, float] | None:
        """Pine ATR stop from the signal-bar ohlc4 and an RR target, frozen at entry."""
        if not self._atr.initialized:
            return None
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        atr_band = self._atr.value * float(self.config.atr_multiple)
        if side == OrderSide.BUY:
            stop = ohlc4 - atr_band
            risk = price - stop
            return stop, price + risk * float(self.config.take_profit_rr)
        stop = ohlc4 + atr_band
        risk = stop - price
        return stop, price - risk * float(self.config.take_profit_rr)

    def _open(self, side: OrderSide, price: float, levels: tuple[float, float] | None) -> bool:
        if levels is None:
            # Never open without the entry-frozen protective stop.
            return False
        if not self._enter(side, price):
            return False
        self._stop_price, self._take_price = levels
        self._bracket_long = side == OrderSide.BUY
        return True

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _check_bracket(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        if self._stop_price is None or self._take_price is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        hit = False
        if is_long and (low <= self._stop_price or high >= self._take_price):
            hit = True
        if is_short and (high >= self._stop_price or low <= self._take_price):
            hit = True
        if hit:
            self._latch_exit(True)
        return hit

    def _bracket_matches(self, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return bool(
            positions
            and self._stop_price is not None
            and self._take_price is not None
            and self._bracket_long == is_long
        )

    def _clear_bracket(self) -> None:
        self._stop_price = None
        self._take_price = None

    def _flip(self, side: OrderSide, price: float, bar: Bar) -> None:
        """Close the opposite position first; open only once actually flat."""
        levels = self._bracket_levels(side, price, bar)
        self._clear_bracket()
        self._deferred_entry = (side, price, levels) if levels is not None else None
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_bracket()
        if self._deferred_entry is None:
            return
        side, price, levels = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, levels)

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
        self._clear_bracket()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._atr.reset()
        self._bar_index = -1
        self._res_points.clear()
        self._sup_points.clear()
        self._res_y = self._sup_y = 0.0
        self._prev_close = None
        self._prev_res_y = None
        self._prev_sup_y = None
        self._stop_price = None
        self._take_price = None
        self._bracket_long = False
        self._exit_pending = False
        self._deferred_entry = None
