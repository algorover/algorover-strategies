from __future__ import annotations

from datetime import timedelta
from typing import Literal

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ema-rsi-macd-trend"

Signal = Literal["LONG", "SHORT"]
ExitReason = Literal["STOP_LOSS", "TAKE_PROFIT"]


def multi_ema_signal(
    ema_fastest: float,
    ema_fast: float,
    ema_slow: float,
    ema_slowest: float,
    previous_macd_line: float,
    macd_line: float,
    rsi: float,
    rsi_midpoint: float,
) -> Signal | None:
    """Return the source entry signal for one completed bar."""
    crossed_zero = (
        previous_macd_line <= 0.0 < macd_line
        or previous_macd_line >= 0.0 > macd_line
    )
    if not crossed_zero:
        return None

    bullish_cascade = ema_fastest > ema_fast > ema_slow > ema_slowest
    bearish_cascade = ema_fastest < ema_fast < ema_slow < ema_slowest
    if bullish_cascade and rsi > rsi_midpoint:
        return "LONG"
    if bearish_cascade and rsi < rsi_midpoint:
        return "SHORT"
    return None


def bar_exit_reason(
    position_side: int,
    open_price: float,
    high_price: float,
    low_price: float,
    stop_loss: float,
    take_profit: float,
) -> ExitReason | None:
    """Return the first source exit reached by the next bar's price path."""
    if position_side == 1:
        if open_price <= stop_loss:
            return "STOP_LOSS"
        if open_price >= take_profit:
            return "TAKE_PROFIT"
        high_first = abs(open_price - high_price) < abs(open_price - low_price)
        if high_first:
            if high_price >= take_profit:
                return "TAKE_PROFIT"
            if low_price <= stop_loss:
                return "STOP_LOSS"
        else:
            if low_price <= stop_loss:
                return "STOP_LOSS"
            if high_price >= take_profit:
                return "TAKE_PROFIT"
    elif position_side == -1:
        # A buy limit above the opening price is immediately marketable.
        if open_price <= take_profit:
            return "TAKE_PROFIT"
        if open_price >= stop_loss:
            return "STOP_LOSS"
        low_first = abs(open_price - low_price) < abs(open_price - high_price)
        if low_first:
            if low_price <= take_profit:
                return "TAKE_PROFIT"
            if high_price >= stop_loss:
                return "STOP_LOSS"
        else:
            if high_price >= stop_loss:
                return "STOP_LOSS"
            if low_price <= take_profit:
                return "TAKE_PROFIT"
    return None


class _PineRsi:
    """Compute Pine RSI from Wilder moving averages of close changes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.change_count = 0

    @property
    def initialized(self) -> bool:
        return self.change_count >= self.period

    def update_raw(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.change_count < self.period:
            self.average_gain += gain / self.period
            self.average_loss += loss / self.period
            self.change_count += 1
        else:
            weight = self.period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.period
            self.average_loss = (self.average_loss * weight + loss) / self.period

        if self.initialized:
            if self.average_loss == 0.0:
                self.value = 100.0 if self.average_gain > 0.0 else 50.0
            else:
                relative_strength = self.average_gain / self.average_loss
                self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.change_count = 0


class _Indicators:
    """Maintain the four EMAs, Pine RSI, and standard EMA MACD state."""

    def __init__(
        self,
        ema_fastest_period: int,
        ema_fast_period: int,
        ema_slow_period: int,
        ema_slowest_period: int,
        rsi_period: int,
        macd_fast_period: int,
        macd_slow_period: int,
        macd_signal_period: int,
    ) -> None:
        self.ema_fastest = ExponentialMovingAverage(ema_fastest_period)
        self.ema_fast = ExponentialMovingAverage(ema_fast_period)
        self.ema_slow = ExponentialMovingAverage(ema_slow_period)
        self.ema_slowest = ExponentialMovingAverage(ema_slowest_period)
        self.rsi = _PineRsi(rsi_period)
        self.macd_fast = ExponentialMovingAverage(macd_fast_period)
        self.macd_slow = ExponentialMovingAverage(macd_slow_period)
        self.macd_signal = ExponentialMovingAverage(macd_signal_period)
        self.previous_macd_line: float | None = None
        self.macd_line = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self.ema_fastest.initialized
            and self.ema_fast.initialized
            and self.ema_slow.initialized
            and self.ema_slowest.initialized
            and self.rsi.initialized
            and self.macd_fast.initialized
            and self.macd_slow.initialized
            and self.macd_signal.initialized
            and self.previous_macd_line is not None
        )

    def update_raw(self, close: float) -> None:
        self.ema_fastest.update_raw(close)
        self.ema_fast.update_raw(close)
        self.ema_slow.update_raw(close)
        self.ema_slowest.update_raw(close)
        self.rsi.update_raw(close)
        self.macd_fast.update_raw(close)
        self.macd_slow.update_raw(close)

        if self.macd_fast.initialized and self.macd_slow.initialized:
            next_macd_line = self.macd_fast.value - self.macd_slow.value
            if self.previous_macd_line is None:
                self.previous_macd_line = next_macd_line
            else:
                self.previous_macd_line = self.macd_line
            self.macd_line = next_macd_line
            self.macd_signal.update_raw(next_macd_line)

    def reset(self) -> None:
        self.ema_fastest.reset()
        self.ema_fast.reset()
        self.ema_slow.reset()
        self.ema_slowest.reset()
        self.rsi.reset()
        self.macd_fast.reset()
        self.macd_slow.reset()
        self.macd_signal.reset()
        self.previous_macd_line = None
        self.macd_line = 0.0


class MultiEmaRsiMacdTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 482458."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fastest_period: PositiveInt = 5
    ema_fast_period: PositiveInt = 14
    ema_slow_period: PositiveInt = 34
    ema_slowest_period: PositiveInt = 55
    rsi_period: PositiveInt = 14
    rsi_midpoint: PositiveFloat = 50.0
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    take_profit_multiplier: PositiveFloat = 3.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.063925
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class MultiEmaRsiMacdTrend(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 482458.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy fixed 1-unit
    order maps to ``order_fraction`` at the median benchmark-window close. A reversal
    closes reduce-only first and opens only in ``on_position_closed`` once flat with no
    pending orders (the source sent one double-size netting order). The source EMA stop
    and take-profit exits cancel open orders and close reduce-only, latching until flat
    with nothing pending. A net position without source stop state or a strategy
    position record (restart) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal
    and exit latch.
    """

    def __init__(self, config: MultiEmaRsiMacdTrendConfig) -> None:
        super().__init__(config)
        ema_periods = (
            config.ema_fastest_period,
            config.ema_fast_period,
            config.ema_slow_period,
            config.ema_slowest_period,
        )
        if tuple(sorted(ema_periods)) != ema_periods or len(set(ema_periods)) != 4:
            raise ValueError("EMA periods must be strictly increasing")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("The MACD fast period must be less than the slow period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.indicators = _Indicators(
            config.ema_fastest_period,
            config.ema_fast_period,
            config.ema_slow_period,
            config.ema_slowest_period,
            config.rsi_period,
            config.macd_fast_period,
            config.macd_slow_period,
            config.macd_signal_period,
        )
        self.position_side = 0
        self.stop_loss: float | None = None
        self.take_profit: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.indicators.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if self._has_pending_orders():
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        actual_side = 1 if is_long else (-1 if is_short else 0)
        # Restart or state mismatch: never hold a position without source stop state.
        unprotected = in_position and (
            actual_side != self.position_side
            or self.stop_loss is None
            or self._strategy_entry() is None
        )
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                self._clear_trade_state()
                self.indicators.update_raw(bar.close.as_double())
                return
            self._clear_trade_state()
            in_position = False

        if self._source_exit_reached(bar):
            self._latch_exit(in_position)
            self._clear_trade_state()
            self.indicators.update_raw(bar.close.as_double())
            return

        self.indicators.update_raw(bar.close.as_double())
        if not self.indicators.initialized:
            return

        assert self.indicators.previous_macd_line is not None
        signal = multi_ema_signal(
            self.indicators.ema_fastest.value,
            self.indicators.ema_fast.value,
            self.indicators.ema_slow.value,
            self.indicators.ema_slowest.value,
            self.indicators.previous_macd_line,
            self.indicators.macd_line,
            self.indicators.rsi.value,
            self.config.rsi_midpoint,
        )
        side = None
        if signal == "LONG" and self.position_side != 1:
            side = OrderSide.BUY
        elif signal == "SHORT" and self.position_side != -1:
            side = OrderSide.SELL
        if side is not None:
            close = bar.close.as_double()
            if in_position:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (side, close, self.indicators.ema_slow.value)
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_trade_state()
            elif self._enter(side, close):
                self.position_side = 1 if side == OrderSide.BUY else -1

        if self.position_side != 0:
            self.stop_loss = self.indicators.ema_slow.value
            self.take_profit = self.stop_loss * self.config.take_profit_multiplier

    def _source_exit_reached(self, bar: Bar) -> bool:
        if self.position_side == 0 or self.stop_loss is None or self.take_profit is None:
            return False
        reason = bar_exit_reason(
            self.position_side,
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            self.stop_loss,
            self.take_profit,
        )
        return reason is not None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        """Submit one managed-size opening; the caller proves the account is flat."""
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop_loss = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        if self._enter(side, price):
            self.position_side = 1 if side == OrderSide.BUY else -1
            self.stop_loss = stop_loss
            self.take_profit = stop_loss * self.config.take_profit_multiplier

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _clear_trade_state(self) -> None:
        self.position_side = 0
        self.stop_loss = None
        self.take_profit = None

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicators.reset()
        self._clear_trade_state()
        self._exit_pending = False
        self._deferred_entry = None
