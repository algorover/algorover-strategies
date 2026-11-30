from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor, sqrt
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-moving-average-trend"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


def _pine_length(value: float) -> int:
    """Convert a positive Pine length expression to its effective integer length."""
    return max(1, int(value))


def _pine_round(value: float) -> int:
    """Match Pine's positive-number rounding used by the source strategy."""
    return max(1, floor(value + 0.5))


def _wma(values: Sequence[float | None], length: int) -> list[float | None]:
    """Return a WMA series with ``None`` until a complete input window exists."""
    output: list[float | None] = [None] * len(values)
    denominator = length * (length + 1) / 2.0
    for index in range(length - 1, len(values)):
        window = values[index - length + 1 : index + 1]
        if any(value is None for value in window):
            continue
        output[index] = sum(
            weight * float(value)
            for weight, value in enumerate(window, start=1)
        ) / denominator
    return output


def _ema(values: Sequence[float | None], length: int) -> list[float | None]:
    """Return an EMA series seeded by the first complete simple average."""
    output: list[float | None] = [None] * len(values)
    alpha = 2.0 / (length + 1.0)
    seed: list[float] = []
    previous: float | None = None
    for index, value in enumerate(values):
        if value is None:
            continue
        numeric = float(value)
        if previous is None:
            seed.append(numeric)
            if len(seed) < length:
                continue
            previous = sum(seed[-length:]) / length
        else:
            previous = alpha * numeric + (1.0 - alpha) * previous
        output[index] = previous
    return output


def hull_series(values: Sequence[float], length: int, mode: str = "Hma") -> list[float | None]:
    """Calculate the source HMA, EHMA, or THMA output for every input bar."""
    if length <= 0:
        raise ValueError("length must be positive")
    normalized = mode.lower()
    source: list[float | None] = [float(value) for value in values]
    if normalized == "hma":
        half = _wma(source, _pine_length(length / 2.0))
        full = _wma(source, length)
        combined = [
            None if fast is None or slow is None else 2.0 * fast - slow
            for fast, slow in zip(half, full)
        ]
        return _wma(combined, _pine_round(sqrt(length)))
    if normalized == "ehma":
        half = _ema(source, _pine_length(length / 2.0))
        full = _ema(source, length)
        combined = [
            None if fast is None or slow is None else 2.0 * fast - slow
            for fast, slow in zip(half, full)
        ]
        return _ema(combined, _pine_round(sqrt(length)))
    if normalized == "thma":
        effective = _pine_length(length / 2.0)
        third = _wma(source, _pine_length(effective / 3.0))
        half = _wma(source, _pine_length(effective / 2.0))
        full = _wma(source, effective)
        combined = [
            None
            if fast is None or middle is None or slow is None
            else 3.0 * fast - middle - slow
            for fast, middle, slow in zip(third, half, full)
        ]
        return _wma(combined, effective)
    raise ValueError(f"Unsupported Hull variation: {mode}")


def hull_trend_signal(
    values: Sequence[float],
    length: int = 55,
    mode: str = "Hma",
) -> int:
    """Return 1 for a rising Hull line, -1 for a falling line, or 0 if unready."""
    output = hull_series(values, length, mode)
    if len(output) < 3 or output[-1] is None or output[-3] is None:
        return 0
    if output[-1] > output[-3]:
        return 1
    if output[-1] < output[-3]:
        return -1
    return 0


class DynamicMovingAverageTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 55
    hull_variation: str = "Hma"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicMovingAverageTrend(Strategy):
    """Long-only Hull trend strategy migrated from FMZ strategy 436100.

    The source enters long while the current Hull value is above its value two
    bars earlier. Because Pine restricts entries to long, the opposite short
    entry closes an existing long without opening a short position.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    is checked on completed bars from the actual average fill and latches a reduce-only exit
    until flat with no pending orders.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the account-balance
    ``notional_fraction``; stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicMovingAverageTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        if config.hull_variation.lower() not in {"hma", "ehma", "thma"}:
            raise ValueError(f"Unsupported Hull variation: {config.hull_variation}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.length) * 3 + 8)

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        blocked, is_long = self._guard(bar)
        if blocked or signal == 0 or self._has_pending():
            return

        if signal < 0:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long:
            self._enter_long(bar.close.as_double())

    def _guard(self, bar: Bar) -> tuple[bool, bool]:
        """Run the stop/latch path. Returns (blocked, is_long)."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if is_short or self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            # A net short is never opened by this long-only strategy; close it reduce-only.
            if self._latch_exit(in_position):
                return True, is_long
            return False, False
        return False, is_long

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _advance(self, bar: Bar) -> int:
        self._closes.append(bar.close.as_double())
        return hull_trend_signal(
            list(self._closes),
            length=int(self.config.length),
            mode=self.config.hull_variation,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
