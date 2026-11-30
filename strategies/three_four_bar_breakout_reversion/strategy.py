from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "three-four-bar-breakout-reversion"


@dataclass(frozen=True)
class Candle:
    """Normalized OHLC values consumed by the pure setup detector."""

    open: float
    high: float
    low: float
    close: float

    @property
    def size(self) -> float:
        return abs(self.high - self.low)

    @property
    def body_size(self) -> float:
        return abs(self.open - self.close)


@dataclass(frozen=True)
class SetupSignals:
    """Return structure for the four plotted Pine setup conditions."""

    three_bar_bull: bool = False
    three_bar_bear: bool = False
    four_bar_bull: bool = False
    four_bar_bear: bool = False

    @property
    def enter_long(self) -> bool:
        return self.three_bar_bull or self.four_bar_bull

    @property
    def enter_short(self) -> bool:
        # The source passes the bull condition to the three-bar short entry's
        # `when` argument, so a three-bar bear setup never submits that order.
        return self.four_bar_bear


def is_gap_bar(candle: Candle, atr: float, size_multiplier: float, body_ratio: float) -> bool:
    """Return whether a candle matches the source wide-body condition."""
    return candle.size > atr * size_multiplier and candle.body_size >= candle.size * body_ratio


def _collecting_bull(candle: Candle, gap: Candle, top_tolerance: float) -> bool:
    return (
        candle.size < gap.size / 2.0
        and candle.low > gap.close - gap.size / 2.0
        and candle.close <= gap.close + gap.size * top_tolerance
    )


def _collecting_bear(candle: Candle, gap: Candle, top_tolerance: float) -> bool:
    return (
        candle.size < gap.size / 2.0
        and candle.high < gap.close + gap.size / 2.0
        and candle.close >= gap.close - gap.size * top_tolerance
    )


def detect_setups(
    candles: list[Candle],
    gap_flags: list[bool],
    top_tolerance: float,
) -> SetupSignals:
    """Return source-equivalent three-bar and four-bar setup flags."""
    if len(candles) != len(gap_flags):
        raise ValueError("candles and gap_flags must have equal lengths")
    if len(candles) < 3:
        return SetupSignals()

    trigger = candles[-1]
    gap3, collect3 = candles[-3], candles[-2]
    three_bull_trigger = (
        trigger.close > collect3.close
        and trigger.close > gap3.close
        and trigger.high > collect3.high
        and trigger.high > gap3.high
    )
    three_bear_trigger = (
        trigger.close < collect3.close
        and trigger.close < gap3.close
        and trigger.high < collect3.high
        and trigger.high < gap3.high
    )
    three_bar_bull = gap_flags[-3] and _collecting_bull(collect3, gap3, top_tolerance) and three_bull_trigger
    three_bar_bear = gap_flags[-3] and _collecting_bear(collect3, gap3, top_tolerance) and three_bear_trigger

    if len(candles) < 4:
        return SetupSignals(three_bar_bull=three_bar_bull, three_bar_bear=three_bar_bear)

    gap4, collect_first, collect_second = candles[-4], candles[-3], candles[-2]
    prior = (collect_first, collect_second, gap4)
    four_bull_trigger = all(trigger.close > candle.close and trigger.high > candle.high for candle in prior)
    four_bear_trigger = all(trigger.close < candle.close and trigger.high < candle.high for candle in prior)
    return SetupSignals(
        three_bar_bull=three_bar_bull,
        three_bar_bear=three_bar_bear,
        four_bar_bull=(
            gap_flags[-4]
            and _collecting_bull(collect_first, gap4, top_tolerance)
            and _collecting_bull(collect_second, gap4, top_tolerance)
            and four_bull_trigger
        ),
        four_bar_bear=(
            gap_flags[-4]
            and _collecting_bear(collect_first, gap4, top_tolerance)
            and _collecting_bear(collect_second, gap4, top_tolerance)
            and four_bear_trigger
        ),
    )


def stop_price_for_signal(signals: SetupSignals, candles: list[Candle]) -> float | None:
    """Return the source stop level for the executable setup."""
    if signals.three_bar_bull:
        return candles[-2].low
    if signals.four_bar_bull:
        return min(candles[-2].low, candles[-3].low)
    if signals.four_bar_bear:
        return max(candles[-2].high, candles[-3].high)
    return None


def take_profit_price(entry_price: float, stop_price: float, is_long: bool, multiplier: float) -> float:
    """Return the fixed source reward target from entry and stop prices."""
    if is_long:
        return entry_price + (entry_price - stop_price) * multiplier
    return entry_price - (stop_price - entry_price) * multiplier


class ThreeFourBarBreakoutReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 435706."""

    instrument_id: InstrumentId
    bar_type: BarType
    gap_bar_multiplier: float = 1.5
    gap_body_ratio: float = 0.65
    top_tolerance: float = 0.10
    profit_multiplier: PositiveFloat = 2.0
    atr_period: PositiveInt = 1000
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 30000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00203777
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00245


class ThreeFourBarBreakoutReversion(Strategy):
    """Trade the source three-bar and four-bar price-action setups."""

    def __init__(self, config: ThreeFourBarBreakoutReversionConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period)
        self._candles: list[Candle] = []
        self._gap_flags: list[bool] = []
        self._pending_stop: float | None = None
        self._protection_submitted = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float | None] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_setup(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._update_setup(bar)
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if self._exit_pending and self._latch_exit(bool(positions)):
            return
        if positions:
            position = positions[0]
            if self._pending_stop is None or self._stop_breached(bar, is_long=position.is_long):
                # No stop state (e.g. after restart) or the stop level was crossed on a completed bar
                # before the resting stop could protect it: close instead of holding unprotected.
                self._latch_exit(True)
                return
            if not self._protection_submitted:
                self._submit_protection(
                    is_long=position.is_long,
                    entry_price=float(position.avg_px_open),
                    quantity=position.quantity.as_double(),
                )

            reverse = (position.is_long and signals.enter_short) or (position.is_short and signals.enter_long)
            if reverse:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                # Open the opposite side only after the close fills and nothing is pending.
                self._deferred_entry = (
                    OrderSide.SELL if position.is_long else OrderSide.BUY,
                    bar.close.as_double(),
                    stop_price_for_signal(signals, self._candles),
                )
            return

        if self._protection_submitted:
            self.cancel_all_orders(self.config.instrument_id)
        self._protection_submitted = False
        if self._has_pending_orders():
            return
        if signals.enter_long:
            self._open(OrderSide.BUY, bar.close.as_double(), stop_price_for_signal(signals, self._candles))
        elif signals.enter_short:
            self._open(OrderSide.SELL, bar.close.as_double(), stop_price_for_signal(signals, self._candles))

    def _stop_breached(self, bar: Bar, *, is_long: bool) -> bool:
        assert self._pending_stop is not None
        if is_long:
            return bar.low.as_double() <= self._pending_stop
        return bar.high.as_double() >= self._pending_stop

    def _update_setup(self, bar: Bar) -> SetupSignals:
        candle = Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self.atr.update_raw(candle.high, candle.low, candle.close)
        gap = self.atr.initialized and is_gap_bar(
            candle,
            self.atr.value,
            float(self.config.gap_bar_multiplier),
            float(self.config.gap_body_ratio),
        )
        self._candles.append(candle)
        self._gap_flags.append(gap)
        self._candles = self._candles[-4:]
        self._gap_flags = self._gap_flags[-4:]
        return detect_setups(self._candles, self._gap_flags, float(self.config.top_tolerance))

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float, stop: float | None) -> None:
        assert self.instrument is not None
        if stop is None:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        self._pending_stop = stop
        self._protection_submitted = False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._pending_stop = None
        self._protection_submitted = False
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_opening_order():
            return
        self._open(*entry)

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

    def _has_opening_order(self) -> bool:
        """Non-reduce-only working orders; protective orders still being cancelled do not count."""
        orders = list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
        orders += list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
        return any(not order.is_reduce_only for order in orders)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _submit_protection(self, *, is_long: bool, entry_price: float, quantity: float) -> None:
        assert self.instrument is not None
        assert self._pending_stop is not None
        target = take_profit_price(
            entry_price,
            self._pending_stop,
            is_long,
            float(self.config.profit_multiplier),
        )
        try:
            order_quantity = self.instrument.make_qty(quantity, round_down=True)
            stop_price = self.instrument.make_price(self._pending_stop)
            target_price = self.instrument.make_price(target)
        except ValueError:
            return
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=order_quantity,
                trigger_price=stop_price,
                reduce_only=True,
            )
        )
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=order_quantity,
                price=target_price,
                reduce_only=True,
            )
        )
        self._protection_submitted = True

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.atr.reset()
        self._candles.clear()
        self._gap_flags.clear()
        self._pending_stop = None
        self._protection_submitted = False
