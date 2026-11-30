from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from datetime import UTC
from datetime import datetime
from datetime import timedelta
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tue-adx-macd-confluence-strategy"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


class TueAdxMacdConfluenceStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable Pine strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    restrict_trading_times: bool = True
    trading_session: str = "0930-1600:23456"
    stop_loss_value: PositiveFloat = 1.0
    adx_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 10
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074
    warmup_days: PositiveInt = 7


class TueAdxMacdConfluenceStrategy(Strategy):
    """Trade DMI and MACD confluence with session-gated reversals.

    Entries follow the retained Pine trade state. A neutral confluence exit or
    a fixed-price stop does not reset that state, so the same direction cannot
    re-enter until an opposite confluence has occurred.

    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap (replacing the fixed 1-unit order). A reversal cancels the stop,
    closes reduce-only first and opens the new side once flat with nothing pending. The
    reduce-only stop covers the filled quantity; a position without a working stop (for
    example after a restart) gets it rebuilt from ``avg_px_open``, or is closed through a
    reduce-only exit latch when that level is already crossed or the entry is unknown.
    """

    _SOURCE_BAR_DURATION = timedelta(hours=4)
    _SESSION_TIMEZONE = ZoneInfo("America/New_York")

    def __init__(self, config: TueAdxMacdConfluenceStrategyConfig) -> None:
        super().__init__(config)
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("macd_fast_period must be less than macd_slow_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_value < 0.001:
            raise ValueError("stop_loss_value must be at least 0.001")
        self._session_start, self._session_end, self._session_days = self._parse_session(
            config.trading_session
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._smoothed_tr = 0.0
        self._smoothed_plus_dm = 0.0
        self._smoothed_minus_dm = 0.0
        self._dmi_samples = 0
        self._smoothed_dx = 0.0
        self._adx_samples = 0
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self._macd_samples = 0
        self._trade_state = 0
        self._previous_long_check = False
        self._previous_short_check = False
        self._entry_order_ids: set[object] = set()
        self._protective_stop = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._update_dmi(data)
            self._update_macd(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_entry, short_entry, long_exit, short_exit = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        if self._restart_guard(close):
            return
        if self._has_inflight_order():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        entry_allowed = self._is_entry_time(bar)
        side = None
        if entry_allowed and long_entry and not is_long:
            side = OrderSide.BUY
        elif entry_allowed and short_entry and not is_short:
            side = OrderSide.SELL
        if side is not None:
            self._cancel_protective_stop()
            if is_long or is_short:
                # Close first; the new side opens only once actually flat with nothing pending.
                self._deferred_entry = (side, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if self._has_pending():
                return
            self._enter(side, close)
            return
        if (is_long and long_exit) or (is_short and short_exit):
            self._cancel_protective_stop()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        di_plus, di_minus, _ = self._update_dmi(bar)
        macd, signal = self._update_macd(bar.close.as_double())
        if None in (di_plus, di_minus, macd, signal):
            return False, False, False, False
        return self._transition(float(di_plus), float(di_minus), float(macd), float(signal))

    def _transition(
        self,
        di_plus: float,
        di_minus: float,
        macd: float,
        signal: float,
    ) -> tuple[bool, bool, bool, bool]:
        """Advance Pine trade state and return entry and exit flags."""
        long_check = di_plus > di_minus and macd > signal
        short_check = di_minus > di_plus and signal > macd
        previous_trade = self._trade_state
        if long_check:
            self._trade_state = 1
        elif short_check:
            self._trade_state = -1
        long_entry = previous_trade != 1 and self._trade_state == 1
        short_entry = previous_trade != -1 and self._trade_state == -1
        long_exit = self._previous_long_check and not long_check
        short_exit = self._previous_short_check and not short_check
        self._previous_long_check = long_check
        self._previous_short_check = short_check
        return long_entry, short_entry, long_exit, short_exit

    def _update_dmi(self, bar: Bar) -> tuple[float | None, float | None, float | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._previous_close is None:
            self._previous_high = high
            self._previous_low = low
            self._previous_close = close
            return None, None, None
        assert self._previous_high is not None
        assert self._previous_low is not None
        upward_move = high - self._previous_high
        downward_move = self._previous_low - low
        plus_dm = upward_move if upward_move > downward_move and upward_move > 0.0 else 0.0
        minus_dm = downward_move if downward_move > upward_move and downward_move > 0.0 else 0.0
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        period = self.config.adx_length
        if self._dmi_samples < period:
            self._smoothed_tr += true_range
            self._smoothed_plus_dm += plus_dm
            self._smoothed_minus_dm += minus_dm
            self._dmi_samples += 1
        else:
            self._smoothed_tr += true_range - self._smoothed_tr / period
            self._smoothed_plus_dm += plus_dm - self._smoothed_plus_dm / period
            self._smoothed_minus_dm += minus_dm - self._smoothed_minus_dm / period
        if self._dmi_samples < period or self._smoothed_tr == 0.0:
            return None, None, None
        di_plus = 100.0 * self._smoothed_plus_dm / self._smoothed_tr
        di_minus = 100.0 * self._smoothed_minus_dm / self._smoothed_tr
        denominator = di_plus + di_minus
        dx = 0.0 if denominator == 0.0 else 100.0 * abs(di_plus - di_minus) / denominator
        smoothing = self.config.adx_smoothing
        if self._adx_samples < smoothing:
            self._smoothed_dx += dx
            self._adx_samples += 1
            adx = self._smoothed_dx / smoothing if self._adx_samples == smoothing else None
        else:
            self._smoothed_dx += dx - self._smoothed_dx / smoothing
            adx = self._smoothed_dx / smoothing
        return di_plus, di_minus, adx

    def _update_macd(self, close: float) -> tuple[float | None, float | None]:
        self._fast_ema = self._ema(self._fast_ema, close, self.config.macd_fast_period)
        self._slow_ema = self._ema(self._slow_ema, close, self.config.macd_slow_period)
        macd = self._fast_ema - self._slow_ema
        self._signal_ema = self._ema(self._signal_ema, macd, self.config.macd_signal_period)
        self._macd_samples += 1
        required = self.config.macd_slow_period + self.config.macd_signal_period - 1
        if self._macd_samples < required:
            return None, None
        return macd, self._signal_ema

    @staticmethod
    def _ema(previous: float | None, value: float, period: int) -> float:
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return previous + alpha * (value - previous)

    def _is_entry_time(self, bar: Bar) -> bool:
        if not self.config.restrict_trading_times:
            return True
        close_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        open_time = (close_time - self._SOURCE_BAR_DURATION).astimezone(self._SESSION_TIMEZONE)
        pine_day = (open_time.isoweekday() % 7) + 1
        minute = open_time.hour * 60 + open_time.minute
        return (
            pine_day in self._session_days
            and self._session_start <= minute < self._session_end
        )

    @staticmethod
    def _parse_session(value: str) -> tuple[int, int, frozenset[int]]:
        """Parse Pine HHMM-HHMM:days syntax into minute and day values."""
        try:
            time_range, day_text = value.split(":", maxsplit=1)
            start_text, end_text = time_range.split("-", maxsplit=1)
            start = int(start_text[:2]) * 60 + int(start_text[2:])
            end = int(end_text[:2]) * 60 + int(end_text[2:])
            days = frozenset(int(day) for day in day_text)
        except (TypeError, ValueError) as exc:
            raise ValueError("trading_session must use HHMM-HHMM:days syntax") from exc
        if (
            len(start_text) != 4
            or len(end_text) != 4
            or not 0 <= start < 24 * 60
            or not 0 <= end <= 24 * 60
            or start >= end
            or not days
            or not days.issubset(set(range(1, 8)))
        ):
            raise ValueError("trading_session contains an unsupported range")
        return start, end, days

    def _has_inflight_order(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _restart_guard(self, close: float) -> bool:
        """Rebuild a missing reduce-only stop from the actual fill; True while the exit latch runs."""
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending:
            return self._latch_exit(is_long or is_short)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if not (is_long or is_short):
            # Flat: a reduce-only stop left behind is an orphan.
            if open_orders and not inflight and all(o.is_reduce_only for o in open_orders):
                for order in open_orders:
                    self.cancel_order(order)
                self._protective_stop = None
            return False
        if inflight or any(
            o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit(True)
        entry_side = OrderSide.BUY if is_long else OrderSide.SELL
        stop = self._stop_trigger_value(entry, entry_side, float(self.config.stop_loss_value))
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
            return self._latch_exit(True)
        self._submit_stop(entry_side, positions[0].quantity, stop)
        return False

    def _submit_stop(self, entry_side: OrderSide, quantity, trigger_value: float) -> None:
        self._protective_stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if entry_side == OrderSide.BUY else OrderSide.BUY,
            quantity=quantity,
            trigger_price=self.instrument.make_price(trigger_value),
            reduce_only=True,
        )
        self.submit_order(self._protective_stop)

    def on_order_filled(self, event) -> None:
        if event.client_order_id not in self._entry_order_ids or self.instrument is None:
            if self._protective_stop is not None and (
                event.client_order_id == self._protective_stop.client_order_id
            ):
                self._protective_stop = None
                # A partially filled stop leaves exposure: latch reduce-only closes until flat.
                instrument_id = self.config.instrument_id
                if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
                    self._latch_exit(True)
            return
        if self._exit_pending:
            return
        trigger_value = self._stop_trigger_value(
            event.last_px.as_double(),
            event.order_side,
            float(self.config.stop_loss_value),
        )
        quantity_value = event.last_qty.as_double()
        stop = self._protective_stop
        if stop is not None and not stop.is_closed:
            # A later partial fill of the same entry widens the stop to the filled size.
            quantity_value += stop.quantity.as_double()
            self.cancel_order(stop)
        self._protective_stop = None
        if trigger_value <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(quantity_value, round_down=True)
        except ValueError:
            return
        self._submit_stop(event.order_side, quantity, trigger_value)

    @staticmethod
    def _stop_trigger_value(fill_price: float, entry_side: OrderSide, distance: float) -> float:
        """Return the Pine absolute stop price for a completed entry fill."""
        return fill_price - distance if entry_side == OrderSide.BUY else fill_price + distance

    def _cancel_protective_stop(self) -> None:
        if self._protective_stop is None:
            return
        if not self._protective_stop.is_closed:
            self.cancel_order(self._protective_stop)
        self._protective_stop = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._cancel_protective_stop()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._previous_high = self._previous_low = self._previous_close = None
        self._smoothed_tr = self._smoothed_plus_dm = self._smoothed_minus_dm = 0.0
        self._dmi_samples = 0
        self._smoothed_dx = 0.0
        self._adx_samples = 0
        self._fast_ema = self._slow_ema = self._signal_ema = None
        self._macd_samples = 0
        self._trade_state = 0
        self._previous_long_check = self._previous_short_check = False
        self._entry_order_ids.clear()
        self._protective_stop = None
