from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "sma-fvg-pullback"


@dataclass(frozen=True)
class CrossoverDecision:
    """Return the crossover direction and the optional qualified entry direction."""

    crossover_direction: str | None
    entry_direction: str | None


def update_fvg_bounds(
    previous_low: float | None,
    previous_high: float | None,
    *,
    current_low: float,
    current_high: float,
    prior_low: float,
    prior_high: float,
) -> tuple[float | None, float | None]:
    """Return bounds while preserving the source valuewhen truthiness behavior."""
    fvg_was_initialized = previous_low is not None and previous_high is not None
    engulfing_bar = prior_high < current_high and prior_low > current_low
    if fvg_was_initialized or engulfing_bar:
        return current_low, current_high
    return None, None


def crossover_decision(
    closes: list[float],
    *,
    current_low: float,
    current_high: float,
    fvg_low: float | None,
    fvg_high: float | None,
    sma_short_length: int,
    sma_long_length: int,
) -> CrossoverDecision:
    """Return the source crossover and entry decision for the current closed bar."""
    if len(closes) < sma_long_length + 1:
        return CrossoverDecision(None, None)

    previous_short = sum(closes[-sma_short_length - 1 : -1]) / sma_short_length
    previous_long = sum(closes[-sma_long_length - 1 : -1]) / sma_long_length
    current_short = sum(closes[-sma_short_length:]) / sma_short_length
    current_long = sum(closes[-sma_long_length:]) / sma_long_length

    crossed_up = previous_short <= previous_long and current_short > current_long
    crossed_down = previous_short >= previous_long and current_short < current_long
    if crossed_up:
        entry = "LONG" if fvg_low is not None and current_low <= fvg_low else None
        return CrossoverDecision("LONG", entry)
    if crossed_down:
        entry = "SHORT" if fvg_high is not None and current_high >= fvg_high else None
        return CrossoverDecision("SHORT", entry)
    return CrossoverDecision(None, None)


class SmaFvgPullbackConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily SMA crossover and FVG pullback strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_short_length: PositiveInt = 8
    sma_long_length: PositiveInt = 20
    warmup_days: PositiveInt = 32
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.5065e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00011


class SmaFvgPullback(Strategy):
    """Faithful bar-based migration of FMZ strategy 458272.

    Strategy Refactor V3 (2026-09-26): the source fixed 1 SOL order is mapped to
    ``leverage x order_fraction`` of initial capital (median daily SOLUSDT close 75.065
    over the benchmark window, at the original venue leverage 10) and every opening order
    goes through the shared managed capital-fraction decision with the Runtime exposure
    snapshot. The source already closes an opposite position first; the qualified new
    side now opens in ``on_position_closed`` only once the account is flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: SmaFvgPullbackConfig) -> None:
        super().__init__(config)
        if config.sma_short_length >= config.sma_long_length:
            raise ValueError("Short SMA length must be less than long SMA length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")

        self.instrument: Instrument | None = None
        self.bars: deque[Bar] = deque(maxlen=config.sma_long_length + 1)
        self.fvg_low: float | None = None
        self.fvg_high: float | None = None
        self.pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_state(bar)
        decision = self._current_decision()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if decision.crossover_direction is None:
            return

        side = OrderSide.BUY if decision.crossover_direction == "LONG" else OrderSide.SELL
        has_opposite_position = (side == OrderSide.BUY and is_short) or (
            side == OrderSide.SELL and is_long
        )
        close = bar.close.as_double()

        if has_opposite_position:
            self.pending_entry = (side, close) if decision.entry_direction is not None else None
            self.cancel_all_orders(iid)
            self.close_all_positions(iid, reduce_only=True)
            return

        already_on_side = (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        )
        if decision.entry_direction is not None and not already_on_side and not self._has_orders():
            self._submit_market(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self.pending_entry is None:
            return
        side, price = self.pending_entry
        self.pending_entry = None
        if self._exit_pending or not self._is_flat() or self._has_orders():
            return
        self._submit_market(side, price)

    def _update_state(self, bar: Bar) -> None:
        if self.bars:
            previous = self.bars[-1]
            self.fvg_low, self.fvg_high = update_fvg_bounds(
                self.fvg_low,
                self.fvg_high,
                current_low=bar.low.as_double(),
                current_high=bar.high.as_double(),
                prior_low=previous.low.as_double(),
                prior_high=previous.high.as_double(),
            )
        self.bars.append(bar)

    def _current_decision(self) -> CrossoverDecision:
        current = self.bars[-1]
        return crossover_decision(
            [bar.close.as_double() for bar in self.bars],
            current_low=current.low.as_double(),
            current_high=current.high.as_double(),
            fvg_low=self.fvg_low,
            fvg_high=self.fvg_high,
            sma_short_length=self.config.sma_short_length,
            sma_long_length=self.config.sma_long_length,
        )

    def _entry_price(self) -> float | None:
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
        entry = self._entry_price()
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
        self.pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_market(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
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

    def on_stop(self) -> None:
        self.pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bars.clear()
        self.fvg_low = None
        self.fvg_high = None
        self.pending_entry = None
        self._exit_pending = False
