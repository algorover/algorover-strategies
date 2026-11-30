from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "t-step-lsma"


class StepLsmaCalculator:
    """Calculate the Pine-compatible step line and its direction changes."""

    def __init__(self, length: int, smoothing_constant: float) -> None:
        if length < 2:
            raise ValueError("The length must be at least two")
        if not 0.0 <= smoothing_constant <= 1.0:
            raise ValueError("The smoothing constant must be between zero and one")

        self.length = length
        self.smoothing_constant = smoothing_constant
        self.sources: deque[float] = deque(maxlen=length + 1)
        self.source_changes: deque[float] = deque(maxlen=length)
        self.step_values: deque[float] = deque(maxlen=length)
        self.previous_lsma: float | None = None
        self.previous_alpha: float | None = None
        self.step_value: float | None = None
        self.oscillator = 0
        self.cumulative_step_distance = 0.0
        self.sample_index = -1

    def update(self, close: float) -> tuple[bool, bool]:
        """Update one close and return ``(buy_signal, sell_signal)``."""
        self.sample_index += 1
        previous_source = self.sources[-1] if self.sources else None
        previous_step = self.step_value
        previous_oscillator = self.oscillator

        lsma_seed = self.previous_lsma if self.previous_lsma is not None else close
        source = (
            self.smoothing_constant * close
            + (1.0 - self.smoothing_constant) * lsma_seed
        )
        if previous_source is not None:
            self.source_changes.append(abs(source - previous_source))
        self.sources.append(source)

        baseline = previous_step if previous_step is not None else source
        self.cumulative_step_distance += abs(source - baseline)
        threshold = self._threshold(source)
        if threshold is not None and source > baseline + threshold:
            self.step_value = source
        elif threshold is not None and source < baseline - threshold:
            self.step_value = source
        else:
            self.step_value = baseline
        self.step_values.append(self.step_value)

        self.previous_lsma = self._calculate_lsma()
        if previous_step is not None:
            if self.step_value > previous_step:
                self.oscillator = 1
            elif self.step_value < previous_step:
                self.oscillator = 0

        return (
            self.oscillator > previous_oscillator,
            self.oscillator < previous_oscillator,
        )

    def _threshold(self, source: float) -> float | None:
        """Return the adaptive threshold, or None during Pine warm-up."""
        if self.sample_index == 0 or len(self.sources) <= self.length:
            return None
        if len(self.source_changes) < self.length:
            return None

        total_change = sum(self.source_changes)
        if total_change == 0.0:
            return None
        efficiency_ratio = 1.0 - abs(source - self.sources[0]) / total_change
        return (
            self.cumulative_step_distance
            / self.sample_index
            * (1.0 + efficiency_ratio)
        )

    def _calculate_lsma(self) -> float | None:
        """Return the regression estimate used by the next smoothed source."""
        if len(self.sources) < self.length or len(self.step_values) < self.length:
            return None

        sources = list(self.sources)[-self.length :]
        steps = list(self.step_values)
        source_mean = sum(sources) / self.length
        step_mean = sum(steps) / self.length
        step_variance = sum((value - step_mean) ** 2 for value in steps)
        if step_variance == 0.0:
            alpha = self.previous_alpha
        else:
            alpha = sum(
                (step - step_mean) * (source - source_mean)
                for source, step in zip(sources, steps)
            ) / step_variance
            self.previous_alpha = alpha
        if alpha is None:
            return None

        beta = source_mean - alpha * step_mean
        return alpha * self.step_value + beta

    def reset(self) -> None:
        """Clear all recursive Pine series state."""
        self.sources.clear()
        self.source_changes.clear()
        self.step_values.clear()
        self.previous_lsma = None
        self.previous_alpha = None
        self.step_value = None
        self.oscillator = 0
        self.cumulative_step_distance = 0.0
        self.sample_index = -1


class TStepLsmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving representable defaults from FMZ strategy 370711."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 100
    smoothing_constant: float = 0.5
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.2e-05


class TStepLsma(Strategy):
    """Trade both directions when the FMZ T-Step LSMA step line reverses.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed 1
    HYPE order maps to order_fraction 6.1133e-05 of initial_capital 100000 at the
    original venue leverage 10 (median HYPE daily close 61.133, 2026-05-22..2026-08-20).
    V3 adds a ``stop_loss_pct`` loss exit (not in the source) from the actual average
    entry (``avg_px_open``) on completed bars; it cancels open orders and latches
    reduce-only closes until flat with nothing pending. A position without a strategy
    record is closed. A reversal closes first and opens the new side only after
    ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: TStepLsmaConfig) -> None:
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
        self.calculator = StepLsmaCalculator(
            int(config.length),
            float(config.smoothing_constant),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        """Update the step line; return ``(buy_signal, sell_signal)`` on tradable bars."""
        signals = self.calculator.update(bar.close.as_double())
        return signals if trade else None

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.calculator.reset()
        self._exit_pending = False
        self._deferred_entry = None
