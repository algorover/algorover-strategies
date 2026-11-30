from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def percentile_rank(current: float, history: tuple[float, ...], length: int) -> float | None:
    """Return Pine's strict rank of the current value against prior values."""
    if len(history) < length:
        return None
    return sum(current > value for value in history[-length:]) / length * 100.0


def crossed_above(previous: float | None, current: float, threshold: float) -> bool:
    return previous is not None and current > threshold and previous <= threshold


def crossed_below(previous: float | None, current: float, threshold: float) -> bool:
    return previous is not None and current < threshold and previous >= threshold


STRATEGY_SLUG = "premium-double-trend-filter-ma-ratio"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")


class PremiumDoubleTrendFilterMaRatioConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 50
    oscillator_threshold_buy: float = 10.0
    oscillator_threshold_sell: float = 90.0
    bb_length: PositiveInt = 20
    bb_source: str = "close"
    bb_deviation: PositiveFloat = 2.0
    bb_width_threshold: float = 30.0
    use_bb_filter: bool = True
    use_trend_filter: bool = True
    trend_filter_period_1: PositiveInt = 50
    trend_filter_period_2: PositiveInt = 200
    use_second_trend_filter: bool = True
    use_exit_strategies: bool = True
    use_take_profit: bool = True
    take_profit_ticks: PositiveInt = 150
    use_stop_loss: bool = True
    stop_loss_ticks: PositiveInt = 100
    use_combined_exit: bool = True
    combined_exit_ticks: PositiveInt = 50
    use_time_filter: bool = False
    start_hour: int = 8
    end_hour: int = 16
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class PremiumDoubleTrendFilterMaRatio(Strategy):
    """MA-ratio percentile crossings with volatility and dual-trend filters.

    This is a native bar-based port of FMZ strategy 436900. It retains the
    source's three-minute bars, strict percentile comparisons, optional UTC
    hour filter, long/short reversal entries, and tick-denominated exits. The
    combined exit is intentionally long-only, matching the source order call.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy 10% of account balance maps to ``order_fraction``
    0.1 at leverage 1). Entries carry the source tick bracket as reduce-only venue
    take-profit and stop-loss orders; ``use_stop_loss`` must stay enabled so every
    position has a loss exit. A reversal (only reachable while no bracket order is
    live, as in the source) closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. A position
    without a live reduce-only stop order (for example after a restart) gets its stop
    rebuilt from the actual average entry price and the preset tick distance, checked
    on completed bars; a breach closes reduce-only through a latch (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, mandatory stop-loss,
    close-then-open reversal, restart stop rebuild and exit latch.
    """

    _SOURCES = {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: PremiumDoubleTrendFilterMaRatioConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.bb_source not in self._SOURCES:
            raise ValueError("bb_source is not supported")
        if not config.use_stop_loss:
            raise ValueError("use_stop_loss must be enabled: every position needs a loss exit")
        _validate_managed(config)
        if not 0 <= config.start_hour <= 23 or not 0 <= config.end_hour <= 23:
            raise ValueError("time filter hours must be within [0, 23]")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(int(config.fast_length))
        self._slow_ma = SimpleMovingAverage(int(config.slow_length))
        self._bb_ma = SimpleMovingAverage(int(config.bb_length))
        self._trend_1 = SimpleMovingAverage(int(config.trend_filter_period_1))
        self._trend_2 = SimpleMovingAverage(int(config.trend_filter_period_2))
        self._bb_values: deque[float] = deque(maxlen=int(config.bb_length))
        self._ratio_history: deque[float] = deque(maxlen=int(config.slow_length))
        self._width_history: deque[float] = deque(maxlen=int(config.bb_length))
        self._previous_oscillator: float | None = None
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
        long_sig, short_sig = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._protected() and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not self.config.use_exit_strategies or self._has_pending():
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Rebuilt tick stop from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        _, loss_ticks = self._effective_exit_ticks(OrderSide.BUY if is_long else OrderSide.SELL)
        distance = float(loss_ticks) * self.instrument.price_increment.as_double()
        if is_long:
            return low <= entry - distance
        return high >= entry + distance

    def _protected(self) -> bool:
        """Return whether a reduce-only stop order still guards the open position."""
        orders = list(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
        ) + list(
            self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id),
        )
        return any(
            order.is_reduce_only and order.order_type == OrderType.STOP_MARKET for order in orders
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _signals(self, bar: Bar) -> tuple[bool, bool]:
        signals = self._advance(bar, trade=True)
        if signals is None:
            return False, False
        return signals

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        source = self._source_value(bar)
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._bb_ma.update_raw(source)
        self._trend_1.update_raw(close)
        self._trend_2.update_raw(close)
        self._bb_values.append(source)

        oscillator: float | None = None
        if self._fast_ma.initialized and self._slow_ma.initialized and self._slow_ma.value != 0.0:
            ratio = float(self._fast_ma.value) / float(self._slow_ma.value) * 100.0
            oscillator = percentile_rank(
                ratio,
                tuple(self._ratio_history),
                int(self.config.slow_length),
            )
            self._ratio_history.append(ratio)

        width_percentile: float | None = None
        if self._bb_ma.initialized and len(self._bb_values) == int(self.config.bb_length):
            mean = float(self._bb_ma.value)
            variance = sum((value - mean) ** 2 for value in self._bb_values) / len(self._bb_values)
            width = 2.0 * float(self.config.bb_deviation) * variance**0.5
            width_percentile = percentile_rank(
                width,
                tuple(self._width_history),
                int(self.config.bb_length),
            )
            self._width_history.append(width)

        if oscillator is None:
            return None
        previous = self._previous_oscillator
        self._previous_oscillator = oscillator
        long_signal = crossed_above(previous, oscillator, self.config.oscillator_threshold_buy)
        short_signal = crossed_below(previous, oscillator, self.config.oscillator_threshold_sell)

        if self.config.use_bb_filter:
            accepted = (
                width_percentile is not None
                and width_percentile < self.config.bb_width_threshold
            )
            long_signal = long_signal and accepted
            short_signal = short_signal and accepted
        if self.config.use_trend_filter:
            trend_1_ready = self._trend_1.initialized
            long_signal = long_signal and trend_1_ready and close > float(self._trend_1.value)
            short_signal = short_signal and trend_1_ready and close < float(self._trend_1.value)
            if self.config.use_second_trend_filter:
                trend_2_ready = self._trend_2.initialized
                long_signal = long_signal and trend_2_ready and close > float(self._trend_2.value)
                short_signal = short_signal and trend_2_ready and close < float(self._trend_2.value)
        if self.config.use_time_filter:
            hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).hour
            in_window = self.config.start_hour <= hour <= self.config.end_hour
            long_signal = long_signal and in_window
            short_signal = short_signal and in_window

        if not trade:
            return None
        return long_signal, short_signal

    def _source_value(self, bar: Bar) -> float:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = self.config.bb_source
        if source == "open":
            return open_
        if source == "high":
            return high
        if source == "low":
            return low
        if source == "hl2":
            return (high + low) / 2.0
        if source == "hlc3":
            return (high + low + close) / 3.0
        if source == "hlcc4":
            return (high + low + 2.0 * close) / 4.0
        if source == "ohlc4":
            return (open_ + high + low + close) / 4.0
        return close

    def _effective_exit_ticks(self, side: OrderSide) -> tuple[int | None, int | None]:
        profit = int(self.config.take_profit_ticks) if self.config.use_take_profit else None
        loss = int(self.config.stop_loss_ticks) if self.config.use_stop_loss else None
        if side == OrderSide.BUY and self.config.use_combined_exit:
            combined = int(self.config.combined_exit_ticks)
            profit = combined if profit is None else min(profit, combined)
            loss = combined if loss is None else min(loss, combined)
        return profit, loss

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        """Submit the entry with its reduce-only tick bracket (TP/SL children)."""
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        profit_ticks, loss_ticks = self._effective_exit_ticks(side)
        if profit_ticks is None and loss_ticks is None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            return

        assert self.instrument is not None
        tick = self.instrument.price_increment.as_double()
        direction = 1.0 if side == OrderSide.BUY else -1.0
        tp_price = (
            self.instrument.make_price(reference_price + direction * profit_ticks * tick)
            if profit_ticks is not None
            else None
        )
        sl_price = (
            self.instrument.make_price(reference_price - direction * loss_ticks * tick)
            if loss_ticks is not None
            else None
        )
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=tp_price,
            tp_post_only=False,
            sl_trigger_price=sl_price,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._bb_ma.reset()
        self._trend_1.reset()
        self._trend_2.reset()
        self._bb_values.clear()
        self._ratio_history.clear()
        self._width_history.clear()
        self._previous_oscillator = None
