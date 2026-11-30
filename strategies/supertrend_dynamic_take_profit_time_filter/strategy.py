from __future__ import annotations

from datetime import datetime, timedelta, timezone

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
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-dynamic-take-profit-time-filter"


def _is_time_in_range(
    utc_hour: int,
    use_time_filter: bool,
    time_from: int,
    time_to: int,
) -> bool:
    """Return whether a UTC bar-open hour falls in the source MSK session."""
    if not use_time_filter:
        return True
    msk_hour = (utc_hour + 3) % 24
    if time_from <= time_to:
        return time_from <= msk_hour < time_to
    return msk_hour >= time_from or msk_hour < time_to


def _entry_signals(
    crossed_up: bool,
    crossed_down: bool,
    close: float,
    use_price_filter: bool,
    price_threshold: float,
    in_session: bool,
) -> tuple[bool, bool]:
    """Return the source long and short entry flags in that order."""
    price_allows_long = not use_price_filter or close > price_threshold
    price_allows_short = not use_price_filter or close < price_threshold
    return (
        crossed_up and price_allows_long and in_session,
        crossed_down and price_allows_short and in_session,
    )


def _take_profit_hit(
    is_long: bool,
    is_short: bool,
    close: float,
    entry_price: float | None,
    take_profit_percent: float,
) -> bool:
    """Return whether the bar close reaches the fixed entry-based target."""
    if entry_price is None:
        return False
    fraction = take_profit_percent / 100.0
    if is_long:
        return close >= entry_price * (1.0 + fraction)
    if is_short:
        return close <= entry_price * (1.0 - fraction)
    return False


class _PineSuperTrend:
    """Reproduce Pine SuperTrend band carry and direction changes."""

    def __init__(self, factor: float) -> None:
        self.factor = factor
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.line: float | None = None
        self.previous_close: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        atr: float,
    ) -> tuple[bool, bool]:
        """Return upward and downward direction-change signals."""
        midpoint = (high + low) / 2.0
        raw_upper = midpoint + self.factor * atr
        raw_lower = midpoint - self.factor * atr
        previous_line = self.line

        if self.upper_band is None or self.lower_band is None or self.previous_close is None:
            upper = raw_upper
            lower = raw_lower
            line = upper
        else:
            previous_upper = self.upper_band
            previous_lower = self.lower_band
            upper = (
                raw_upper
                if raw_upper < previous_upper or self.previous_close > previous_upper
                else previous_upper
            )
            lower = (
                raw_lower
                if raw_lower > previous_lower or self.previous_close < previous_lower
                else previous_lower
            )
            if previous_line == previous_upper:
                line = lower if close > upper else upper
            else:
                line = upper if close < lower else lower

        crossed_up = (
            previous_line is not None
            and self.previous_close is not None
            and close > line
            and self.previous_close <= previous_line
        )
        crossed_down = (
            previous_line is not None
            and self.previous_close is not None
            and close < line
            and self.previous_close >= previous_line
        )
        self.upper_band = upper
        self.lower_band = lower
        self.line = line
        self.previous_close = close
        return crossed_up, crossed_down

    def reset(self) -> None:
        self.upper_band = None
        self.lower_band = None
        self.line = None
        self.previous_close = None


class SupertrendDynamicTakeProfitTimeFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 23
    supertrend_factor: PositiveFloat = 1.8
    trade_mode: str = "Both"
    take_profit_percent: PositiveFloat = 1.5
    price_threshold: float = 10000.0
    use_price_filter: bool = False
    use_time_filter: bool = True
    time_from: int = 0
    time_to: int = 23
    bar_interval_hours: PositiveInt = 2
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.007671


class SupertrendDynamicTakeProfitTimeFilter(Strategy):
    """Trade Pine SuperTrend direction changes with source filters and TP.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source fixed
    ``trade_size`` 0.01 BTC maps to ``order_fraction`` at the benchmark-window median
    close). A reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with no pending orders. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry, then latches until flat with nothing
    pending. After a restart the take-profit reference is rebuilt from the actual
    average entry.
    """

    def __init__(self, config: SupertrendDynamicTakeProfitTimeFilterConfig) -> None:
        super().__init__(config)
        if config.trade_mode not in {"Long Only", "Short Only", "Both"}:
            raise ValueError("trade_mode must be Long Only, Short Only, or Both")
        if not 0 <= config.time_from <= 23 or not 0 <= config.time_to <= 23:
            raise ValueError("time_from and time_to must be between 0 and 23")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._supertrend = _PineSuperTrend(config.supertrend_factor)
        self._entry_price: float | None = None
        self._entry_order_ids: set[object] = set()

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        crossed_up, crossed_down = self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._entry_price = None
                return
            is_long = is_short = in_position = False
        if not self.atr.initialized or self._has_pending():
            return
        if in_position and self._entry_price is None:
            # Restart without local fill state: take profit uses the actual average entry.
            self._entry_price = self._fill_price()

        close = bar.close.as_double()
        open_time_ns = bar.ts_event - int(
            timedelta(hours=self.config.bar_interval_hours).total_seconds() * 1_000_000_000,
        )
        utc_hour = datetime.fromtimestamp(open_time_ns / 1_000_000_000, timezone.utc).hour
        in_session = _is_time_in_range(
            utc_hour,
            self.config.use_time_filter,
            self.config.time_from,
            self.config.time_to,
        )
        long_entry, short_entry = _entry_signals(
            crossed_up,
            crossed_down,
            close,
            self.config.use_price_filter,
            self.config.price_threshold,
            in_session,
        )

        if self.config.trade_mode == "Both":
            if long_entry and not is_long:
                self._open(OrderSide.BUY, close, in_position)
                return
            if short_entry and not is_short:
                self._open(OrderSide.SELL, close, in_position)
                return
        elif self.config.trade_mode == "Long Only":
            if long_entry and not is_long:
                self._open(OrderSide.BUY, close, in_position)
                return
            if short_entry and is_long:
                self._close_position()
                return
        else:
            if short_entry and not is_short:
                self._open(OrderSide.SELL, close, in_position)
                return
            if long_entry and is_short:
                self._close_position()
                return

        if _take_profit_hit(
            is_long,
            is_short,
            close,
            self._entry_price,
            self.config.take_profit_percent,
        ):
            self._close_position()

    def _open(self, side: OrderSide, price: float, in_position: bool) -> None:
        """Enter when flat; otherwise close reduce-only first and enter once flat."""
        if in_position:
            self._deferred_entry = (side, price)
            self._close_position()
            return
        self._enter(side, price)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.client_order_id in self._entry_order_ids:
            self._entry_price = event.last_px.as_double()
            self._entry_order_ids.discard(event.client_order_id)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        if not self.atr.initialized:
            return False, False
        return self._supertrend.update(high, low, close, self.atr.value)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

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

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._supertrend.reset()
        self._entry_price = None
        self._entry_order_ids.clear()
        self._exit_pending = False
        self._deferred_entry = None
