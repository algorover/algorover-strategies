from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vidya-trend-strategy"


class VidyaTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vidya_length: PositiveInt = 50
    momentum_period: PositiveInt = 9
    max_entries: PositiveInt = 25
    warmup_days: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.04
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _Vidya:
    """Calculate PineScript-compatible VIDYA values from a scalar source."""

    def __init__(self, length: int, momentum_period: int) -> None:
        self._length = length
        self._alpha = 2.0 / (length + 1.0)
        self._momentum_period = momentum_period
        self._sources: deque[float] = deque(maxlen=length)
        self._up_moves: deque[float] = deque(maxlen=momentum_period)
        self._down_moves: deque[float] = deque(maxlen=momentum_period)
        self._previous_source: float | None = None
        self._value: float | None = None

    @property
    def initialized(self) -> bool:
        return self._value is not None

    @property
    def value(self) -> float:
        if self._value is None:
            raise RuntimeError("VIDYA is not initialized")
        return self._value

    def update(self, source: float) -> None:
        self._sources.append(source)
        if self._previous_source is not None:
            change = source - self._previous_source
            self._up_moves.append(max(change, 0.0))
            self._down_moves.append(max(-change, 0.0))
        self._previous_source = source

        if self._value is None:
            if len(self._sources) == self._length:
                self._value = sum(self._sources) / self._length
            return

        up_sum = sum(self._up_moves)
        down_sum = sum(self._down_moves)
        denominator = up_sum + down_sum
        cmo = (up_sum - down_sum) / denominator if denominator else 0.0
        weight = self._alpha * abs(cmo)
        self._value = weight * source + (1.0 - weight) * self._value

    def reset(self) -> None:
        self._sources.clear()
        self._up_moves.clear()
        self._down_moves.clear()
        self._previous_source = None
        self._value = None


def _ohlc4(bar: Bar) -> float:
    """Return the arithmetic mean of open, high, low, and close."""

    return (
        bar.open.as_double()
        + bar.high.as_double()
        + bar.low.as_double()
        + bar.close.as_double()
    ) / 4.0


def _slope_signal(previous: float | None, current: float) -> int:
    """Return 1 for a rising VIDYA, -1 for falling, and 0 otherwise."""

    if previous is None:
        return 0
    if current > previous:
        return 1
    if current < previous:
        return -1
    return 0


class VidyaTrendStrategy(Strategy):
    """Add long exposure while VIDYA rises and flatten when it falls.

    The source submits one 4%-of-equity entry on every rising bar, capped at
    25 entries. It has no short entries, stop-loss, or take-profit orders.

    Managed runtime contract: every pyramid leg goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``): one ``order_fraction`` leg
    per rising bar (4% of initial capital by default), the filled legs counted as gross
    exposure, at most ``max_entries`` legs (``order_fraction x max_entries`` must fit the
    exposure envelope). The source has no loss exit, so a ``stop_loss_pct`` stop from the
    actual average fill (``avg_px_open``) is checked on completed bars; it cancels open
    orders and closes reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed per-leg sizing (replaces
    ``allocation_pct`` of account balance), percent loss exit and exit latch.
    """

    def __init__(self, config: VidyaTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.order_fraction * config.max_entries > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._vidya = _Vidya(int(config.vidya_length), int(config.momentum_period))
        self._previous_vidya: float | None = None
        self._entry_count = 0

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
            self._advance(data, emit_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance(bar, emit_signal=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            # Actually flat with nothing pending: the leg cycle restarts.
            self._entry_count = 0
        if signal == 0 or self._has_pending():
            return
        if signal < 0:
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0
            return
        if self._entry_count < int(self.config.max_entries):
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, emit_signal: bool) -> int:
        self._vidya.update(_ohlc4(bar))
        if not self._vidya.initialized:
            return 0

        current = self._vidya.value
        signal = _slope_signal(self._previous_vidya, current) if emit_signal else 0
        self._previous_vidya = current
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _enter(self, price: float) -> None:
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
        self._entry_count += 1

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._vidya.reset()
        self._previous_vidya = None
        self._entry_count = 0
        self._exit_pending = False
