from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-moving-average-crossover-trend-following-strategy-with-adaptive-c06b14ff"


class DynamicMovingAverageCrossoverTrendFollowingStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving the representable defaults of FMZ strategy 476263."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 12
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 5.0
    dynamic_take_profit_pct: PositiveFloat = 20.0
    dynamic_stop_loss_pct: PositiveFloat = 2.5
    warmup_days: PositiveInt = 12
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DynamicMovingAverageCrossoverTrendFollowingStrategy(Strategy):
    """Trade the source long-only SMA crossover with close-adjusted bracket levels.

    Managed runtime: the single long entry is sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot and is placed only when flat with no pending
    orders. The source take-profit/stop-loss bracket and the bearish crossover close
    latch a reduce-only exit (open orders cancelled) until actually flat. A long
    position without bracket state takes its entry reference from the actual average fill.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size``; reduce-only exit latch; bracket fallback from the actual fill.
    """

    def __init__(self, config: DynamicMovingAverageCrossoverTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        for name in ("stop_loss_pct", "dynamic_stop_loss_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.slow_length)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_reference: float | None = None
        self._take_profit_price: float | None = None
        self._stop_loss_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start, None, 0, None, None)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            fast, slow = self._record_close(data.close.as_double())
            if fast is not None and slow is not None:
                self._previous_fast = fast
                self._previous_slow = slow

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        fast, slow = self._record_close(close)
        if fast is None or slow is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or is_short:
            # Latched exit (or an unexpected short on this long-only strategy).
            if self._latch_exit(in_position):
                self._store_averages(fast, slow)
                return
            is_long = False
        if is_long and self._entry_reference is None and not self._adopt_fill_reference():
            self._latch_exit(True)
            self._store_averages(fast, slow)
            return
        if is_long and self._exit_touched(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            take_profit_price=self._take_profit_price,
            stop_loss_price=self._stop_loss_price,
        ):
            self._latch_exit(True)
            self._store_averages(fast, slow)
            return

        crossed_up = self._crossed_above(
            fast,
            slow,
            self._previous_fast,
            self._previous_slow,
        )
        crossed_down = self._crossed_above(
            slow,
            fast,
            self._previous_slow,
            self._previous_fast,
        )

        if is_long and crossed_down:
            self._latch_exit(True)
        elif is_long:
            self._take_profit_price, self._stop_loss_price = self._risk_levels(
                entry_price=self._entry_reference,
                close=close,
                take_profit_pct=self.config.take_profit_pct,
                stop_loss_pct=self.config.stop_loss_pct,
                dynamic_take_profit_pct=self.config.dynamic_take_profit_pct,
                dynamic_stop_loss_pct=self.config.dynamic_stop_loss_pct,
            )
        elif crossed_up and not self._has_pending_orders():
            self._enter_long(close)

        self._store_averages(fast, slow)

    def _adopt_fill_reference(self) -> bool:
        """Take the bracket reference from the actual average fill; False fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        avg = float(positions[0].avg_px_open)
        if avg <= 0.0:
            return False
        self._entry_reference = avg
        self._take_profit_price, self._stop_loss_price = self._risk_levels(
            entry_price=avg,
            close=avg,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
            dynamic_take_profit_pct=self.config.dynamic_take_profit_pct,
            dynamic_stop_loss_pct=self.config.dynamic_stop_loss_pct,
        )
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
        """
        self._exit_pending = True
        self._clear_position_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _record_close(self, close: float) -> tuple[float | None, float | None]:
        """Append a close and return the current fast and slow arithmetic means."""
        self._closes.append(close)
        return (
            self._sma(self._closes, self.config.fast_length),
            self._sma(self._closes, self.config.slow_length),
        )

    @staticmethod
    def _sma(values: deque[float], length: int) -> float | None:
        """Return the trailing arithmetic mean or None until enough bars exist."""
        if len(values) < length:
            return None
        return sum(list(values)[-length:]) / length

    @staticmethod
    def _crossed_above(
        current_a: float,
        current_b: float,
        previous_a: float | None,
        previous_b: float | None,
    ) -> bool:
        """Return Pine-compatible crossover semantics for two numeric series."""
        return (
            previous_a is not None
            and previous_b is not None
            and current_a > current_b
            and previous_a <= previous_b
        )

    @staticmethod
    def _risk_levels(
        *,
        entry_price: float | None,
        close: float,
        take_profit_pct: float,
        stop_loss_pct: float,
        dynamic_take_profit_pct: float,
        dynamic_stop_loss_pct: float,
    ) -> tuple[float | None, float | None]:
        """Return (take_profit, stop_loss) using the source close adjustment rule."""
        if entry_price is None:
            return None, None
        if close > entry_price:
            return (
                close * (1.0 + dynamic_take_profit_pct / 100.0),
                close * (1.0 - dynamic_stop_loss_pct / 100.0),
            )
        return (
            entry_price * (1.0 + take_profit_pct / 100.0),
            entry_price * (1.0 - stop_loss_pct / 100.0),
        )

    @staticmethod
    def _exit_touched(
        *,
        high: float,
        low: float,
        take_profit_price: float | None,
        stop_loss_price: float | None,
    ) -> bool:
        """Return whether the active bracket was touched during the completed bar."""
        if take_profit_price is None or stop_loss_price is None:
            return False
        return high >= take_profit_price or low <= stop_loss_price

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, signal_close: float) -> None:
        """Submit one long market entry and initialize the source bracket levels."""
        assert self.instrument is not None
        quantity = self._qty(signal_close)
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_reference = signal_close
        self._take_profit_price, self._stop_loss_price = self._risk_levels(
            entry_price=signal_close,
            close=signal_close,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
            dynamic_take_profit_pct=self.config.dynamic_take_profit_pct,
            dynamic_stop_loss_pct=self.config.dynamic_stop_loss_pct,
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

    def _store_averages(self, fast: float, slow: float) -> None:
        self._previous_fast = fast
        self._previous_slow = slow

    def _clear_position_state(self) -> None:
        self._entry_reference = None
        self._take_profit_price = None
        self._stop_loss_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._previous_fast = None
        self._previous_slow = None
        self._clear_position_state()
