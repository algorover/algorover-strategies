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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fractal-pattern-breakout-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def fractal_high(highs: tuple[float, ...]) -> bool:
    if len(highs) < 3:
        return False
    return highs[-1] == max(highs[-3:])


def fractal_low(lows: tuple[float, ...]) -> bool:
    if len(lows) < 3:
        return False
    return lows[-1] == min(lows[-3:])


def bullish_engulfing(
    *,
    open_px: float,
    close: float,
    prev_open: float,
    prev_close: float,
    low: float,
    high: float,
) -> bool:
    body = prev_open - prev_close
    return (
        open_px < prev_close
        and close > prev_open
        and close > open_px + body * 2.0
        and low < min(open_px, close)
        and high > max(open_px, close)
        and prev_open > prev_close
    )


def bearish_engulfing(
    *,
    open_px: float,
    close: float,
    prev_open: float,
    prev_close: float,
    low: float,
    high: float,
) -> bool:
    body = prev_close - prev_open
    return (
        open_px > prev_close
        and close < prev_open
        and open_px > close + body * 2.0
        and high > max(open_px, close)
        and low < min(open_px, close)
        and prev_open < prev_close
    )


def hammer(*, open_px: float, close: float, high: float, low: float) -> bool:
    span = high - low
    if span <= 0.0 or open_px >= close:
        return False
    mid = (high + low + open_px * 2.0) / 4.0
    return (
        close > mid
        and close - open_px > span * 0.6
        and high - close < span * 0.1
        and open_px - low < span * 0.1
    )


def hanging_man(*, open_px: float, close: float, high: float, low: float) -> bool:
    span = high - low
    if span <= 0.0 or open_px <= close:
        return False
    mid = (high + low + close * 2.0) / 4.0
    return (
        open_px < mid
        and open_px - close > span * 0.6
        and high - open_px < span * 0.1
        and close - low < span * 0.1
    )


class FractalPatternBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class FractalPatternBreakoutFlip(Strategy):
    """Fractal and candlestick pattern breakout with Donchian exit.

    FMZ index 3397 (Fractal-and-Pattern-Based-Quantitative-Trading-Strategy.md).
    Pine: long on ``crossover(close, highest(2)[1])`` with fractal high / bullish
    engulfing / hammer; short symmetric with fractal low / bearish engulfing /
    hanging man; ``strategy.close`` on opposite two-bar Donchian cross.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A flip closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) is measured
    from the actual average entry price (``avg_px_open``) on completed bars, so it is
    rebuilt after a restart; a hit cancels open orders and latches reduce-only closing
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch; order handling moved from ``_advance`` to
    ``on_bar``.
    """

    def __init__(self, config: FractalPatternBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=4)
        self._lows: deque[float] = deque(maxlen=4)
        self._opens: deque[float] = deque(maxlen=3)
        self._closes: deque[float] = deque(maxlen=3)
        self._prev_close: float | None = None
        self._prev_break_high: float | None = None
        self._prev_break_low: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        else:
            # Donchian two-bar cross exits.
            if (signals["exit_long"] and is_long) or (signals["exit_short"] and is_short):
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        prior_close = self._prev_close
        break_high = self._prev_break_high
        break_low = self._prev_break_low

        self._highs.append(high)
        self._lows.append(low)
        self._opens.append(open_px)
        self._closes.append(close)

        if len(self._highs) < 3 or len(self._opens) < 2 or prior_close is None:
            self._prev_close = close
            if len(self._highs) >= 2:
                self._prev_break_high = max(list(self._highs)[-2:])
                self._prev_break_low = min(list(self._lows)[-2:])
            return None

        highs3 = tuple(self._highs)[-3:]
        lows3 = tuple(self._lows)[-3:]
        prev_open = self._opens[-2]
        prev_close = self._closes[-2]

        f_high = fractal_high(highs3)
        f_low = fractal_low(lows3)
        bull_eng = bullish_engulfing(
            open_px=open_px,
            close=close,
            prev_open=prev_open,
            prev_close=prev_close,
            low=low,
            high=high,
        )
        bear_eng = bearish_engulfing(
            open_px=open_px,
            close=close,
            prev_open=prev_open,
            prev_close=prev_close,
            low=low,
            high=high,
        )
        ham = hammer(open_px=open_px, close=close, high=high, low=low)
        hang = hanging_man(open_px=open_px, close=close, high=high, low=low)

        long_sig = (
            break_high is not None
            and crossed_over(prior_close, break_high, close, break_high)
            and (f_high or bull_eng or ham)
        )
        short_sig = (
            break_low is not None
            and crossed_under(prior_close, break_low, close, break_low)
            and (f_low or bear_eng or hang)
        )
        exit_long = break_low is not None and crossed_under(prior_close, break_low, close, break_low)
        exit_short = break_high is not None and crossed_over(prior_close, break_high, close, break_high)

        self._prev_close = close
        self._prev_break_high = max(list(self._highs)[-2:])
        self._prev_break_low = min(list(self._lows)[-2:])

        return {
            "long": long_sig, "short": short_sig,
            "exit_long": exit_long, "exit_short": exit_short,
        }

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
        self._highs.clear()
        self._lows.clear()
        self._opens.clear()
        self._closes.clear()
        self._prev_close = None
        self._prev_break_high = None
        self._prev_break_low = None
        self._exit_pending = False
        self._deferred_entry = None
