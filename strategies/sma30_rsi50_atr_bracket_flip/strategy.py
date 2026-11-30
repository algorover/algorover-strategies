from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1.0) * self.value + value) / self.period
        return self.value


class _PineRsi:
    """Pine RSI on 0-100 scale."""

    def __init__(self, period: int) -> None:
        self._gains = _WilderAverage(period)
        self._losses = _WilderAverage(period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        average_gain = self._gains.update(max(change, 0.0))
        average_loss = self._losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            self.value = 100.0
        elif average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = average_gain / average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value


STRATEGY_SLUG = "sma30-rsi50-atr-bracket-flip"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if config.atr_multiple < 0.1:
        raise ValueError("atr_multiple must be at least 0.1")


class Sma30Rsi50AtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 10
    long_length: PositiveInt = 30
    rsi_length: PositiveInt = 14
    rsi_midline: PositiveFloat = 50.0
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class Sma30Rsi50AtrBracketFlip(Strategy):
    """SMA(10/30) crossover with RSI midline filter and ATR signal-bar brackets.

    FMZ index 5676 (顺势而为的移动平均线交叉策略Going-with-the-Trend-Moving-Average-
    Crossover-Strategy.md). Pine: ``crossover(shortSMA, longSMA)`` long when
    ``rsi > 50`` with stop ``low - atr*2`` and limit ``high + atr*2``; opposite
    for shorts. Brackets set from signal bar extrema. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL`` (lengths unchanged).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite cross closes the open position reduce-only
    first and defers the new entry (with its signal-bar brackets) until
    ``on_position_closed`` proves the account flat with no pending orders. A bracket
    touch cancels open orders and closes reduce-only through a persistent latch until
    flat with nothing pending; a position without bracket state (restart) is closed
    through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch and restart protection.
    """

    def __init__(self, config: Sma30Rsi50AtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short = SimpleMovingAverage(int(config.short_length))
        self._long = SimpleMovingAverage(int(config.long_length))
        self._rsi = _PineRsi(int(config.rsi_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._brackets_armed = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        # A position without bracket state (restart; the signal-bar ATR levels are not
        # recoverable) is closed through the latch rather than held unprotected.
        bracket_exit = in_position and (
            not self._brackets_armed or self._bracket_hit(long=is_long, high=high, low=low)
        )
        if bracket_exit:
            self._clear_brackets()
        if self._exit_pending or bracket_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        atr_val = float(self._atr.value)
        mult = float(self.config.atr_multiple)
        if long_sig and not is_long:
            entry = (OrderSide.BUY, close, low - atr_val * mult, high + atr_val * mult)
        elif short_sig and not is_short:
            entry = (OrderSide.SELL, close, high + atr_val * mult, low - atr_val * mult)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, take = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, stop, take)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on that path.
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

    def _open(self, side: OrderSide, close: float, stop: float, take: float) -> None:
        self._stop_price = stop
        self._take_profit_price = take
        self._brackets_armed = True
        self._enter(side, close)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._short.update_raw(close)
        self._long.update_raw(close)
        rsi_val = self._rsi.update(close)
        self._atr.handle_bar(bar)
        if (
            not self._short.initialized
            or not self._long.initialized
            or rsi_val is None
            or not self._atr.initialized
            or prev_short is None
            or prev_long is None
        ):
            if self._short.initialized and self._long.initialized:
                self._prev_short = float(self._short.value)
                self._prev_long = float(self._long.value)
            return None
        fast = float(self._short.value)
        slow = float(self._long.value)
        crossed_up = prev_short <= prev_long and fast > slow
        crossed_down = prev_short >= prev_long and fast < slow
        mid = float(self.config.rsi_midline)
        long_sig = trade and crossed_up and rsi_val > mid
        short_sig = trade and crossed_down and rsi_val < mid
        self._prev_short = fast
        self._prev_long = slow
        if not trade:
            return False, False
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        # Each level is checked on its own so a non-positive target never disables the stop.
        stop, take = self._stop_price, self._take_profit_price
        if long:
            return (stop > 0.0 and low <= stop) or (take > 0.0 and high >= take)
        return (stop > 0.0 and high >= stop) or (take > 0.0 and low <= take)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._brackets_armed = False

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
        self._exit_pending = False
        self._deferred_entry = None
        self._short.reset()
        self._long.reset()
        self._atr.reset()
        self._prev_short = None
        self._prev_long = None
        self._clear_brackets()
