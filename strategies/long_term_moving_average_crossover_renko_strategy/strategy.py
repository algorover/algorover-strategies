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

STRATEGY_SLUG = "long-term-moving-average-crossover-renko-strategy"


class _Tema:
    """Calculate Pine-style TEMA from three chained EMA indicators."""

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


class _Sma:
    """Calculate a fixed-window simple moving average."""

    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self._length = length

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._length:
            return None
        return sum(self._values) / self._length

    def reset(self) -> None:
        self._values.clear()


class _Smma:
    """Calculate the recursive SMMA used by the FMZ Pine source."""

    def __init__(self, length: int) -> None:
        self._seed_values: deque[float] = deque(maxlen=length)
        self._length = length
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        if self._value is None:
            self._seed_values.append(value)
            if len(self._seed_values) < self._length:
                return None
            self._value = sum(self._seed_values) / self._length
        else:
            self._value = (self._value * (self._length - 1) + value) / self._length
        return self._value

    def reset(self) -> None:
        self._seed_values.clear()
        self._value = None


def _crossed_above(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Match Pine crossover equality semantics."""
    return previous_fast <= previous_slow and fast > slow


def _crossed_below(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Match Pine crossunder equality semantics."""
    return previous_fast >= previous_slow and fast < slow


def _long_signal(
    previous_tema: float,
    previous_sma: float,
    tema: float,
    sma: float,
    smma: float,
) -> bool:
    """Return the source long signal, including its TEMA-below-SMMA filter."""
    return _crossed_above(previous_tema, previous_sma, tema, sma) and tema < smma


def _exit_signal(
    previous_tema: float,
    previous_sma: float,
    tema: float,
    sma: float,
    close: float,
    average_entry_price: float | None,
    gain_protection: bool,
    min_gain_percent: float,
) -> bool:
    """Return whether the one-bar crossunder also passes the optional gain gate."""
    if not _crossed_below(previous_tema, previous_sma, tema, sma):
        return False
    if not gain_protection:
        return True
    if average_entry_price is None:
        return False
    return close >= average_entry_price * (1.0 + min_gain_percent * 0.01)


class LongTermMovingAverageCrossoverRenkoStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tema_length: PositiveInt = 5
    sma_length: PositiveInt = 3
    smma_length: PositiveInt = 30
    min_gain_percent: float = 2.0
    avg_protection: bool = True
    gain_protection: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class LongTermMovingAverageCrossoverRenkoStrategy(Strategy):
    """Port the source long-only TEMA/SMA crossover lifecycle to external bars.

    The source runs on a Renko chart; this port evaluates the same TEMA/SMA/SMMA
    rules on external time bars and builds no Renko bricks. Opening orders go only
    through the shared managed capital-fraction decision with the Runtime exposure
    snapshot, while flat with nothing pending. The added ``stop_loss_pct`` loss exit
    (not in the source, whose gain-protected crossunder exit never closes a loss)
    closes reduce-only when a signal bar low breaches the percentage below the actual
    average entry price, or when a net long has no strategy position record, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: LongTermMovingAverageCrossoverRenkoStrategyConfig) -> None:
        super().__init__(config)
        if config.min_gain_percent < 0.0:
            raise ValueError("min_gain_percent must be non-negative")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tema = _Tema(int(config.tema_length))
        self._tema_sma = _Sma(int(config.sma_length))
        self._smma = _Smma(int(config.smma_length))
        self._previous_tema: float | None = None
        self._previous_sma: float | None = None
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
            self._update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_tema = self._previous_tema
        previous_sma = self._previous_sma
        tema, sma, smma = self._update(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(is_long):
                return
        if (
            tema is None
            or sma is None
            or smma is None
            or previous_tema is None
            or previous_sma is None
            or self._has_pending_orders()
        ):
            return

        close = bar.close.as_double()
        if _long_signal(previous_tema, previous_sma, tema, sma, smma):
            self._enter_long(close)
        elif self.portfolio.is_net_long(self.config.instrument_id) and _exit_signal(
            previous_tema,
            previous_sma,
            tema,
            sma,
            close,
            self._average_entry_price(),
            self.config.gain_protection,
            self.config.min_gain_percent,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        entry = self._average_entry_price()
        if entry is None or entry <= 0.0:
            # Net long without a strategy position record: exit rather than hold unprotected.
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _update(self, close: float) -> tuple[float | None, float | None, float | None]:
        """Update indicators and return ``(tema, tema_sma, close_smma)``."""
        tema = self._tema.update(close)
        sma = self._tema_sma.update(tema) if tema is not None else None
        smma = self._smma.update(close)
        if tema is not None and sma is not None:
            self._previous_tema = tema
            self._previous_sma = sma
        return tema, sma, smma

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter_long(self, price: float) -> None:
        # Pine's default pyramiding setting ignores additional entries while long.
        if self.portfolio.is_net_long(self.config.instrument_id):
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tema.reset()
        self._tema_sma.reset()
        self._smma.reset()
        self._previous_tema = None
        self._previous_sma = None
        self._exit_pending = False
