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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "multi-pattern-candle-breakout-flip"
MIN_STOP_LOSS_PCT = 0.1


def _is_doji(open_: float, high: float, low: float, close: float) -> bool:
    body = abs(close - open_)
    rng = high - low
    return rng > 0.0 and body <= rng * 0.1


def _is_hammer(open_: float, high: float, low: float, close: float) -> bool:
    body = abs(close - open_)
    lower_shadow = open_ - low
    upper_shadow = high - close
    rng = high - low
    return (
        rng > 0.0
        and body <= rng * 0.3
        and lower_shadow > 2.0 * body
        and upper_shadow <= body * 0.3
    )


def _is_pin_bar(open_: float, high: float, low: float, close: float) -> bool:
    body = abs(close - open_)
    upper_shadow = high - max(open_, close)
    lower_shadow = min(open_, close) - low
    return (upper_shadow > body * 2.0 and lower_shadow < body) or (
        lower_shadow > body * 2.0 and upper_shadow < body
    )


class MultiPatternCandleBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiPatternCandleBreakoutFlip(Strategy):
    """Doji, hammer, pin bar and dual-candle breakout entries.

    FMZ index 5735 (Advanced-Multi-Pattern-Breakout-Trading-Strategy.md).
    Long on second green candle after breakout, or bullish pattern breakout above
    prior high; short on second red breakdown or bearish pattern breakdown below
    prior low. Pine defines targets from recent high/low but has no ``strategy.close``;
    opposite entries flip the net position. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Review 2026-08-21: ``lookback_period`` only feeds Pine target boxes
    (``ta.highest``/``ta.lowest``); it must not gate entries.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    source defines no loss exit; a percent stop from the actual average entry
    (``stop_loss_pct``) is checked on completed signal bars and latches: cancel open
    orders and keep closing reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MultiPatternCandleBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        max_len = int(config.lookback_period) + 4
        self._bars: deque[dict[str, float]] = deque(maxlen=max_len)
        self._prev_breakout_green = False
        self._prev_breakdown_red = False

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        # Opposite signal closes first; the new side opens only when flat.
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_breakout_green = self._prev_breakout_green
        prev_breakdown_red = self._prev_breakdown_red
        long_sig = short_sig = False
        if len(self._bars) >= 1:
            prev = self._bars[-1]
            breakout_green = (
                close > prev["high"]
                and prev["close"] <= prev["high"]
                and prev["close"] > prev["open"]
            )
            breakdown_red = (
                close < prev["low"]
                and prev["close"] >= prev["low"]
                and prev["close"] < prev["open"]
            )
            self._prev_breakout_green = breakout_green
            self._prev_breakdown_red = breakdown_red
            if trade:
                is_green = close > open_
                is_red = close < open_
                second_green = is_green and prev_breakout_green
                second_red = is_red and prev_breakdown_red
                cross_up = close > prev["high"] and prev["close"] <= prev["high"]
                cross_down = close < prev["low"] and prev["close"] >= prev["low"]
                pattern_long = (
                    (_is_doji(open_, high, low, close) and cross_up)
                    or (_is_hammer(open_, high, low, close) and cross_up)
                    or (_is_pin_bar(open_, high, low, close) and cross_up)
                )
                pattern_short = (
                    (_is_doji(open_, high, low, close) and cross_down)
                    or (_is_hammer(open_, high, low, close) and cross_down)
                    or (_is_pin_bar(open_, high, low, close) and cross_down)
                )
                long_sig = second_green or pattern_long
                short_sig = second_red or pattern_short
        else:
            self._prev_breakout_green = False
            self._prev_breakdown_red = False

        self._bars.append(
            {"open": open_, "high": high, "low": low, "close": close},
        )
        if not trade:
            return False, False
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._bars.clear()
        self._prev_breakout_green = False
        self._prev_breakdown_red = False
