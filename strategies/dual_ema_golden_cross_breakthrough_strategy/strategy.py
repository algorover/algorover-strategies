from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-golden-cross-breakthrough-strategy"


class DualEmaGoldenCrossBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_trading_session: bool = True
    trade_session: str = "0400-1500"
    use_trailing_stop: bool = True
    take_profit_pips: PositiveFloat = 55.0
    stop_loss_pips: PositiveFloat = 22.0
    fast_zlema_length: PositiveInt = 5
    slow_zlema_length: PositiveInt = 34
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class DualEmaGoldenCrossBreakthrough(Strategy):
    """Trade the source ZLEMA and price crossovers with pip-based exits.

    The source price is each bar's open. A signal may come from the fast ZLEMA
    crossing the slow ZLEMA or from price crossing the fast ZLEMA while both
    averages already agree with that direction.

    Strategy Refactor V3 replaces the source fixed one-unit ``trade_size`` with
    managed ``order_fraction`` sizing through the shared capital-fraction
    decision and the Runtime exposure snapshot. A signal against an open
    position closes it reduce-only first and defers the new entry (session filter
    evaluated on the signal bar) until ``on_position_closed`` proves the account
    flat with no pending orders. The source pip stop (optionally trailing) and
    take profit are kept; a touch cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal and exit latch.
    """

    def __init__(self, config: DualEmaGoldenCrossBreakthroughConfig) -> None:
        super().__init__(config)
        if config.fast_zlema_length >= config.slow_zlema_length:
            raise ValueError("fast_zlema_length must be less than slow_zlema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_pips < 0.1 or config.take_profit_pips < 0.1:
            raise ValueError("stop_loss_pips and take_profit_pips must be at least 0.1")

        self._session_start, self._session_end = self.parse_session(config.trade_session)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_first = ExponentialMovingAverage(int(config.fast_zlema_length))
        self._fast_second = ExponentialMovingAverage(int(config.fast_zlema_length))
        self._slow_first = ExponentialMovingAverage(int(config.slow_zlema_length))
        self._slow_second = ExponentialMovingAverage(int(config.slow_zlema_length))
        self._previous_price: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_price: float | None = None
        self._long_apex: float | None = None
        self._short_apex: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data.open.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        price = bar.open.as_double()
        long_signal, short_signal = self._advance(price)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        self._update_apexes(is_long=is_long, is_short=is_short, high=high, low=low)

        entry_price = self._position_entry_price(is_long or is_short)
        if entry_price is not None and (entry_price <= 0.0 or self.exit_touched(
            is_long=is_long,
            is_short=is_short,
            entry_price=entry_price,
            long_apex=self._long_apex,
            short_apex=self._short_apex,
            high=high,
            low=low,
            stop_distance=self._price_distance(float(self.config.stop_loss_pips)),
            take_distance=self._price_distance(float(self.config.take_profit_pips)),
            use_trailing_stop=self.config.use_trailing_stop,
        )):
            self._latch_exit(True)
            return

        if self.config.use_trading_session and not self.in_session(
            bar.ts_event,
            self._session_start,
            self._session_end,
        ):
            return

        close = bar.close.as_double()
        if long_signal and not is_long:
            self._reverse_to(OrderSide.BUY, close, in_position=is_short)
        elif short_signal and not is_short:
            self._reverse_to(OrderSide.SELL, close, in_position=is_long)

    def _position_entry_price(self, in_position: bool) -> float | None:
        """Return the actual entry price; 0.0 forces an exit for an unrecorded position."""
        if not in_position:
            return None
        if self._entry_price is not None:
            return self._entry_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return 0.0
        return float(positions[0].avg_px_open)

    def _reverse_to(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        """Close an opposite position first; open only once actually flat."""
        if in_position:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def on_position_opened(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._entry_price = float(event.avg_px_open)
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._long_apex = self._entry_price
            self._short_apex = None
        else:
            self._short_apex = self._entry_price
            self._long_apex = None

    def on_position_changed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._entry_price = float(event.avg_px_open)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._entry_price = None
        self._long_apex = None
        self._short_apex = None
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, price: float) -> tuple[bool, bool]:
        """Update both ZLEMAs and return ``(long_signal, short_signal)``."""
        previous_price = self._previous_price
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow

        self._fast_first.update_raw(price)
        self._fast_second.update_raw(float(self._fast_first.value))
        self._slow_first.update_raw(price)
        self._slow_second.update_raw(float(self._slow_first.value))

        long_signal = short_signal = False
        if self._fast_second.initialized and self._slow_second.initialized:
            fast = 2.0 * float(self._fast_first.value) - float(self._fast_second.value)
            slow = 2.0 * float(self._slow_first.value) - float(self._slow_second.value)
            if previous_price is not None and previous_fast is not None and previous_slow is not None:
                average_cross_up = previous_fast <= previous_slow and fast > slow
                average_cross_down = previous_fast >= previous_slow and fast < slow
                price_cross_up = previous_price <= previous_fast and price > fast and fast > slow
                price_cross_down = previous_price >= previous_fast and price < fast and fast < slow
                long_signal = average_cross_up or price_cross_up
                short_signal = average_cross_down or price_cross_down
            self._previous_fast = fast
            self._previous_slow = slow
        self._previous_price = price
        return long_signal, short_signal

    @staticmethod
    def parse_session(value: str) -> tuple[int, int]:
        """Return the source session as start and end minutes after midnight."""
        try:
            start_text, end_text = value.split("-", maxsplit=1)
            start = int(start_text[:2]) * 60 + int(start_text[2:])
            end = int(end_text[:2]) * 60 + int(end_text[2:])
        except (ValueError, IndexError) as exc:
            raise ValueError("trade_session must use HHMM-HHMM format") from exc
        if len(start_text) != 4 or len(end_text) != 4 or not (0 <= start < 1440) or not (0 <= end < 1440):
            raise ValueError("trade_session must contain valid UTC times")
        return start, end

    @staticmethod
    def in_session(ts_event: int, start: int, end: int) -> bool:
        """Return whether a bar event timestamp is inside the UTC session."""
        event_time = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        minute = event_time.hour * 60 + event_time.minute
        if start <= end:
            return start <= minute < end
        return minute >= start or minute < end

    @staticmethod
    def exit_touched(
        *,
        is_long: bool,
        is_short: bool,
        entry_price: float,
        long_apex: float | None,
        short_apex: float | None,
        high: float,
        low: float,
        stop_distance: float,
        take_distance: float,
        use_trailing_stop: bool,
    ) -> bool:
        """Return whether the current bar touched a source exit threshold."""
        if is_long:
            stop_base = long_apex if use_trailing_stop and long_apex is not None else entry_price
            return low <= stop_base - stop_distance or high >= entry_price + take_distance
        if is_short:
            stop_base = short_apex if use_trailing_stop and short_apex is not None else entry_price
            return high >= stop_base + stop_distance or low <= entry_price - take_distance
        return False

    def _update_apexes(self, *, is_long: bool, is_short: bool, high: float, low: float) -> None:
        if is_long:
            self._long_apex = high if self._long_apex is None else max(self._long_apex, high)
        elif is_short:
            self._short_apex = low if self._short_apex is None else min(self._short_apex, low)

    def _price_distance(self, pips: float) -> float:
        assert self.instrument is not None
        return pips * self.instrument.price_increment.as_double() * 10.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._fast_first.reset()
        self._fast_second.reset()
        self._slow_first.reset()
        self._slow_second.reset()
        self._previous_price = None
        self._previous_fast = None
        self._previous_slow = None
        self._entry_price = None
        self._long_apex = None
        self._short_apex = None
        self._exit_pending = False
        self._deferred_entry = None
