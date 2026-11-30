from __future__ import annotations

import math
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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "jupiter-saturn-momentum-ma-cross-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stdev(values: deque[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


class JupiterSaturnMomentumMaCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_ema_length: PositiveInt = 20
    std_dev_length: PositiveInt = 2
    momentum_lookback: PositiveInt = 504
    fast_ma_length: PositiveInt = 50
    slow_ma_length: PositiveInt = 200
    momentum_buy_threshold: PositiveFloat = 25.0
    momentum_sell_threshold: PositiveFloat = 75.0
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 2.5
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class JupiterSaturnMomentumMaCrossBracket(Strategy):
    """EMA/SMA cross with mapped std-dev momentum filter and percent brackets.

    FMZ index 4763 (Jupiter-and-Saturn-Momentum-MA-Crossover-Filtered-Strategy.md).
    Pine arms ``waitingForBuy`` on ``crossover(ema50, sma200)`` and enters long when
    ``close > sma200`` and ``mappedLine < 25``; symmetric short after
    ``crossunder``. ``mappedLine`` normalizes rolling stdev bands around EMA20.
    Bracket exits replace Pine point ``profit``/``loss`` (1000/2500) with 1.0%/2.5%
    of entry. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    2026-08-20: Pine point TP/SL converted to ``take_profit_pct``/``stop_loss_pct``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot; one netting position. An opposite
    signal closes the open position reduce-only first and defers the new side (and
    its brackets) until ``on_position_closed`` proves the account flat with no
    pending orders. A stop hit latches (cancel open orders, keep closing reduce-only)
    until flat with nothing pending; no entry on that path. An open position without
    bracket state (e.g. after a restart) rebuilds its brackets from the actual
    average entry price, or exits when no strategy position record exists.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and stop exit latch.
    """

    def __init__(self, config: JupiterSaturnMomentumMaCrossBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.0 < config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be positive and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._momentum_ema = ExponentialMovingAverage(int(config.momentum_ema_length))
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ma_length))
        self._sma_slow = SimpleMovingAverage(int(config.slow_ma_length))
        self._close_window: deque[float] = deque(maxlen=int(config.std_dev_length))
        self._diff1_window: deque[float] = deque(maxlen=int(config.momentum_lookback))
        self._diff2_window: deque[float] = deque(maxlen=int(config.momentum_lookback))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._waiting_for_buy = False
        self._waiting_for_sell = False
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if (
            in_position
            and not self._exit_pending
            and self._stop_price <= 0.0
            and not self._has_pending()
            and not self._rebuild_brackets(long=is_long)
        ):
            # Net position without a strategy position record: exit, never hold unprotected.
            self._exit_pending = True
        if in_position and not self._exit_pending:
            reason = self._manage_brackets(long=is_long, high=high, low=low)
            if reason == "stop_loss":
                self._exit_pending = True
            elif reason == "take_profit":
                self.close_all_positions(trade_id, reduce_only=True)
        if self._exit_pending:
            self._clear_brackets()
            if self._latch_exit(in_position):
                self._advance(bar, trade=True)
                return
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, close: float) -> None:
        self._clear_brackets()
        if self._enter(side, close):
            self._set_brackets(long=side == OrderSide.BUY, entry=close)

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

    def _rebuild_brackets(self, *, long: bool) -> bool:
        """Rebuild missing brackets from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._set_brackets(long=long, entry=entry)
        return True

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _mapped_line(self, close: float, std_dev: float) -> float | None:
        if not self._momentum_ema.initialized:
            return None
        momentum_ema = float(self._momentum_ema.value)
        diff1 = std_dev
        diff2 = std_dev
        self._diff1_window.append(diff1)
        self._diff2_window.append(diff2)
        if len(self._diff1_window) < int(self.config.momentum_lookback):
            return None
        min_diff1 = min(self._diff1_window)
        max_diff1 = max(self._diff1_window)
        min_diff2 = min(self._diff2_window)
        max_diff2 = max(self._diff2_window)
        span1 = max_diff1 - min_diff1
        span2 = max_diff2 - min_diff2
        if span1 <= 0.0:
            mapped_diff1 = 50.0
        else:
            mapped_diff1 = 50.0 + 50.0 * ((diff1 - min_diff1) / span1)
        if span2 <= 0.0:
            mapped_diff2 = 50.0
        else:
            mapped_diff2 = 50.0 - 50.0 * ((diff2 - min_diff2) / span2)
        return mapped_diff1 if close > momentum_ema else mapped_diff2

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._close_window.append(close)
        self._momentum_ema.update_raw(close)
        self._ema_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        std_dev = _pine_stdev(self._close_window) if len(self._close_window) >= int(
            self.config.std_dev_length
        ) else 0.0
        mapped_line = self._mapped_line(close, std_dev)
        if not all(
            indicator.initialized
            for indicator in (self._momentum_ema, self._ema_fast, self._sma_slow)
        ):
            return None
        fast_val = float(self._ema_fast.value)
        slow_val = float(self._sma_slow.value)
        long_sig = short_sig = False
        if trade and prev_fast is not None and prev_slow is not None and mapped_line is not None:
            cross_up = _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
            cross_dn = _crossed_under(prev_fast, prev_slow, fast_val, slow_val)
            if cross_dn:
                self._waiting_for_buy = False
                self._waiting_for_sell = True
            if cross_up:
                self._waiting_for_sell = False
                self._waiting_for_buy = True
            if (
                self._waiting_for_buy
                and close > slow_val
                and mapped_line < float(self.config.momentum_buy_threshold)
            ):
                long_sig = True
                self._waiting_for_buy = False
            if (
                self._waiting_for_sell
                and close < slow_val
                and mapped_line > float(self.config.momentum_sell_threshold)
            ):
                short_sig = True
                self._waiting_for_sell = False
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _manage_brackets(self, *, long: bool, high: float, low: float) -> str | None:
        """Return the bracket hit on this completed bar; a stop wins over a take-profit."""
        if self._stop_price <= 0.0:
            return None
        hit_stop = low <= self._stop_price if long else high >= self._stop_price
        hit_tp = high >= self._take_profit_price if long else low <= self._take_profit_price
        if hit_stop or hit_tp:
            self._clear_brackets()
            return "stop_loss" if hit_stop else "take_profit"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._exit_pending = False
        self._deferred_entry = None
        self._momentum_ema.reset()
        self._ema_fast.reset()
        self._sma_slow.reset()
        self._close_window.clear()
        self._diff1_window.clear()
        self._diff2_window.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._waiting_for_buy = False
        self._waiting_for_sell = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
