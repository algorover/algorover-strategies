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


STRATEGY_SLUG = "smash-day-type-b-trend-flip"


class SmashDayTypeBTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_lookback: PositiveInt = 80
    max_hold_bars: PositiveInt = 39
    stop_entry_offset: PositiveFloat = 0.001
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class SmashDayTypeBTrendFlip(Strategy):
    """Smash-day type B with 80-bar trend filter and timed exit.

    FMZ index 5114 (突破拉回中的隐形风暴Breakback-Storm-Strategy-in-Hidden-Opportunities.md).
    Executable Pine: long when ``close[1] < low[2]`` and ``close[1] > close[80]`` with
    buy-stop at ``high[1]`` and stop at ``low[1]``; short symmetric with sell-stop at
    ``low[1]`` and stop at ``high[1]``; ``strategy.close`` after ``max_days - 1`` bars.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: fix ``close[80]`` off-by-one and timed exit from signal bar
    (REAL_BUG).

    Strategy Refactor V3 (2026-09-26): buy/sell stops are bar-close triggers followed by
    market orders (no resting venue orders); opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (legacy
    account-balance ``notional_fraction`` 0.3, which replaced fixed contract sizing, maps
    to ``leverage x order_fraction``). A trigger against an open position closes it
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders; when both triggers fire on one bar only the
    long (first in source order) is taken. Source bar stops and the timed exit latch
    (cancel open orders, keep closing reduce-only) until actually flat with nothing
    pending. A position without recorded bar-stop state (e.g. after a restart) is closed
    through the same latch because the source stop level is not a preset distance.
    """

    def __init__(self, config: SmashDayTypeBTrendFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        trend = int(config.trend_lookback)
        self._closes: deque[float] = deque(maxlen=trend + 2)
        self._highs: deque[float] = deque(maxlen=3)
        self._lows: deque[float] = deque(maxlen=3)
        self._pending_long_stop: float | None = None
        self._pending_short_stop: float | None = None
        self._long_stop = 0.0
        self._short_stop = 0.0
        self._bars_since_long_signal = 999
        self._bars_since_short_signal = 999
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        max_hold = int(self.config.max_hold_bars)

        exit_long = exit_short = False
        if not self._exit_pending:
            # No recorded bar stop (e.g. restart): close rather than hold unprotected.
            exit_long = is_long and self._long_stop <= 0.0
            exit_short = is_short and self._short_stop <= 0.0

        if signals is not None:
            if self._pending_long_stop is not None and self._bars_since_long_signal < max_hold:
                self._bars_since_long_signal += 1
            if self._pending_short_stop is not None and self._bars_since_short_signal < max_hold:
                self._bars_since_short_signal += 1
            if is_long and low <= self._long_stop:
                exit_long = True
            elif is_short and high >= self._short_stop:
                exit_short = True
            if self._bars_since_long_signal >= max_hold:
                if is_long:
                    exit_long = True
                elif self._pending_long_stop is not None:
                    self._clear_long()
            if self._bars_since_short_signal >= max_hold:
                if is_short:
                    exit_short = True
                elif self._pending_short_stop is not None:
                    self._clear_short()

        if self._exit_pending or exit_long or exit_short:
            if exit_long:
                self._clear_long()
            if exit_short:
                self._clear_short()
            if self._latch_exit(in_position):
                if signals is not None:
                    self._arm(signals, is_long=False, is_short=False)
                return
            is_long = is_short = in_position = False

        if signals is None:
            return
        self._arm(signals, is_long=is_long, is_short=is_short)

        if self._has_pending():
            return

        side: OrderSide | None = None
        if not is_long and self._pending_long_stop is not None and high >= self._pending_long_stop:
            side = OrderSide.BUY
            self._pending_long_stop = None
            if is_short:
                self._clear_short()
        elif not is_short and self._pending_short_stop is not None and low <= self._pending_short_stop:
            side = OrderSide.SELL
            self._pending_short_stop = None
            if is_long:
                self._clear_long()
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _arm(self, signals: dict, *, is_long: bool, is_short: bool) -> None:
        offset = float(self.config.stop_entry_offset)
        if not is_long and signals["long_entry"]:
            self._pending_long_stop = signals["long_price"] + offset
            self._long_stop = signals["long_stop"]
            self._bars_since_long_signal = 0
        if not is_short and signals["short_entry"]:
            self._pending_short_stop = signals["short_price"] - offset
            self._short_stop = signals["short_stop"]
            self._bars_since_short_signal = 0

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trend = int(self.config.trend_lookback)

        prev_close = self._closes[-1] if self._closes else None
        prev_low2 = self._lows[-2] if len(self._lows) >= 2 else None
        prev_high2 = self._highs[-2] if len(self._highs) >= 2 else None
        prev_high1 = self._highs[-1] if self._highs else None
        prev_low1 = self._lows[-1] if self._lows else None
        trend_close = self._closes[-trend] if len(self._closes) >= trend else None

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)

        if (
            prev_close is None
            or prev_low2 is None
            or prev_high2 is None
            or prev_high1 is None
            or prev_low1 is None
            or trend_close is None
        ):
            return None

        long_trigger = prev_close < prev_low2
        short_trigger = prev_close > prev_high2
        long_filter = prev_close > trend_close
        short_filter = prev_close < trend_close

        result = {
            "long_entry": long_trigger and long_filter,
            "short_entry": short_trigger and short_filter,
            "long_price": prev_high1,
            "long_stop": prev_low1,
            "short_price": prev_low1,
            "short_stop": prev_high1,
        }
        if not trade:
            return None
        return result

    def _clear_long(self) -> None:
        self._long_stop = 0.0
        self._pending_long_stop = None
        self._bars_since_long_signal = 999

    def _clear_short(self) -> None:
        self._short_stop = 0.0
        self._pending_short_stop = None
        self._bars_since_short_signal = 999

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._clear_long()
        self._clear_short()
        self._exit_pending = False
        self._deferred_entry = None
