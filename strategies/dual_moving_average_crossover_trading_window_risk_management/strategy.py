from __future__ import annotations

from datetime import datetime, timedelta, timezone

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
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-trading-window-risk-management"


class DualMovingAverageCrossoverTradingWindowRiskManagementConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 25
    stop_loss_ticks: PositiveInt = 50
    profit_target_ticks: PositiveInt = 50
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00122292
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0015


class DualMovingAverageCrossoverTradingWindowRiskManagement(Strategy):
    """Trade the FMZ dual-SMA crossover during its exact UTC minute window.

    The source condition requires both ``hour >= 8`` and ``minute >= 30`` while
    ``hour < 15``. This intentionally permits only minutes 30-59 of each hour,
    rather than interpreting the expression as one continuous 08:30-15:00 range.
    The source also places both short exit prices below entry. Its short buy-stop
    is therefore marketable once a short position exists, so the port closes that
    position on the next processed bar.

    Strategy Refactor V3: the source fixed ``default_quantity`` is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot.
    Reversals still close first and open from ``on_position_closed`` only when flat
    with nothing pending. The source tick exits and the 15:00 daily close are kept;
    they now latch (cancel open orders, keep closing reduce-only) until flat with
    nothing pending. A position without a signal entry reference uses the actual
    average entry price, and one without any reference is closed.
    """

    def __init__(
        self,
        config: DualMovingAverageCrossoverTradingWindowRiskManagementConfig,
    ) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_price: float | None = None
        self._deferred_entry: OrderSide | None = None
        self._exit_pending = False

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

        long_signal, short_signal = self._advance(bar, trade=True)
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if bar_time.hour == 15 and bar_time.minute == 0:
            self._deferred_entry = None
            if in_position:
                self._latch_exit(in_position)
            return

        if self._risk_exit_triggered(bar, is_long=is_long, is_short=is_short):
            self._latch_exit(in_position)
            return

        if not self._market_open(bar_time.hour, bar_time.minute):
            return
        if not long_signal and not short_signal:
            return

        side = OrderSide.BUY if long_signal else OrderSide.SELL
        self._entry_price = bar.close.as_double()
        same_direction = (long_signal and is_long) or (short_signal and is_short)
        if same_direction:
            return
        if (long_signal and is_short) or (short_signal and is_long):
            self._deferred_entry = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side)

    def on_position_closed(self, event) -> None:
        """Submit a deferred reversal after the closing fill has completed."""
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._deferred_entry
        self._deferred_entry = None
        if side is None or self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        current_fast = float(self._fast.value)
        current_slow = float(self._slow.value)
        signal = (False, False)
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and previous_fast is not None
            and previous_slow is not None
        ):
            signal = self._cross_signal(
                previous_fast,
                previous_slow,
                current_fast,
                current_slow,
            )
        if self._fast.initialized and self._slow.initialized:
            self._previous_fast = current_fast
            self._previous_slow = current_slow
        return signal

    @staticmethod
    def _cross_signal(
        previous_fast: float,
        previous_slow: float,
        current_fast: float,
        current_slow: float,
    ) -> tuple[bool, bool]:
        """Return ``(cross_over, cross_under)`` using Pine crossover rules."""
        cross_over = previous_fast <= previous_slow and current_fast > current_slow
        cross_under = previous_fast >= previous_slow and current_fast < current_slow
        return cross_over, cross_under

    @staticmethod
    def _market_open(hour: int, minute: int) -> bool:
        return hour >= 8 and minute >= 30 and hour < 15

    def _exit_prices(self) -> tuple[float, float] | None:
        """Return the source ``(stop, target)`` prices, both below/above entry.

        Without the signal entry reference the actual average entry price is used.
        """
        entry = self._entry_price if self._entry_price is not None else self._entry_reference()
        if self.instrument is None or entry is None:
            return None
        tick = self.instrument.price_increment.as_double()
        return (
            entry - int(self.config.stop_loss_ticks) * tick,
            entry + int(self.config.profit_target_ticks) * tick,
        )

    def _risk_exit_triggered(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if not is_long and not is_short:
            return False
        prices = self._exit_prices()
        if prices is None:
            # A position without any entry reference: exit rather than hold unprotected.
            return True
        stop_price, target_price = prices
        if is_long:
            return bar.low.as_double() <= stop_price or bar.high.as_double() >= target_price
        if is_short:
            # The source short buy-stop is below entry and becomes marketable immediately.
            return True
        return False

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

    def _entry_reference(self) -> float | None:
        """Return the actual average entry price of the strategy position, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        return entry if entry > 0.0 else None

    def _enter(self, side: OrderSide) -> None:
        if self.instrument is None or self._entry_price is None or self._has_pending():
            return
        quantity = self._quantity(self._entry_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot (never assumes flat)."""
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
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._entry_price = None
        self._deferred_entry = None
        self._exit_pending = False
