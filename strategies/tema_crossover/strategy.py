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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tema-crossover"


class _Tema:
    """Calculate TEMA from three chained repository-supported EMA indicators."""

    def __init__(self, length: int) -> None:
        self._e1 = ExponentialMovingAverage(length)
        self._e2 = ExponentialMovingAverage(length)
        self._e3 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._e1.update_raw(price)
        if not self._e1.initialized:
            return None
        self._e2.update_raw(self._e1.value)
        if not self._e2.initialized:
            return None
        self._e3.update_raw(self._e2.value)
        if not self._e3.initialized:
            return None
        return 3.0 * self._e1.value - 3.0 * self._e2.value + self._e3.value

    def reset(self) -> None:
        self._e1.reset()
        self._e2.reset()
        self._e3.reset()


def _crossed_above(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Match Pine crossover equality semantics."""
    return previous_fast <= previous_slow and fast > slow


def _crossed_below(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Match Pine crossunder equality semantics."""
    return previous_fast >= previous_slow and fast < slow


def _direction_is_up(closes: list[float] | tuple[float, ...], direction_bars: int) -> bool:
    """Return whether the current close is above the close N bars earlier."""
    if len(closes) <= direction_bars:
        return False
    return closes[-1] > closes[-1 - direction_bars]


class TemaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 8
    use_bar_direction: bool = True
    direction_bars: PositiveInt = 2
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class TemaCrossover(Strategy):
    """Enter long on a filtered fast/slow TEMA crossover and exit on crossunder.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source account-
    balance ``notional_fraction`` 1.0 maps to ``leverage x order_fraction``). Per the
    notional_fraction >= 0.84 ruling the source 1.0 keeps leverage 1 with a 1.0
    envelope, so new entries are rejected while current equity is below initial capital.
    V3 adds a ``stop_loss_pct`` loss exit (not in the source) from the actual average
    entry (``avg_px_open``) on completed daily bars; it cancels open orders and latches
    reduce-only closes until flat with nothing pending. A position without a strategy
    record, or an unexpected short, is closed the same way.
    """

    def __init__(self, config: TemaCrossoverConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._fast_tema = _Tema(int(config.fast_length))
        self._slow_tema = _Tema(int(config.slow_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._closes: deque[float] = deque(maxlen=int(config.direction_bars) + 1)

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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        enter_long, exit_long = signals
        if exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        """Update the TEMAs; return ``(enter_long, exit_long)`` on tradable bars."""
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        fast, slow, direction_up, ready = self._update(bar)
        if not trade or not ready or previous_fast is None or previous_slow is None:
            return None
        crossed_up = _crossed_above(previous_fast, previous_slow, fast, slow)
        crossed_down = _crossed_below(previous_fast, previous_slow, fast, slow)
        enter_long = crossed_up and (not self.config.use_bar_direction or direction_up)
        return enter_long, crossed_down

    def _update(self, bar: Bar) -> tuple[float, float, bool, bool]:
        """Update state and return ``(fast, slow, direction_up, ready)``."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        self._closes.append(close)
        direction_up = _direction_is_up(tuple(self._closes), int(self.config.direction_bars))
        fast_value = self._fast_tema.update(hlc3)
        slow_value = self._slow_tema.update(hlc3)
        if fast_value is None or slow_value is None:
            return 0.0, 0.0, direction_up, False
        fast = float(fast_value)
        slow = float(slow_value)
        self._previous_fast = fast
        self._previous_slow = slow
        return fast, slow, direction_up, True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_tema.reset()
        self._slow_tema.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._closes.clear()
        self._exit_pending = False
