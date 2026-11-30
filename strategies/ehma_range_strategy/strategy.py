from __future__ import annotations

from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ehma-range-strategy"

class BorsermanEma:
    """Track the source's zero-seeded recursive EMA for a positive real length."""

    def __init__(self, length: float) -> None:
        if length <= 0.0:
            raise ValueError("EMA length must be positive")
        self.alpha = 2.0 / (length + 1.0)
        self.value = 0.0

    def update(self, value: float) -> float:
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class EhmaRangeSignal:
    """Convert completed closes into the source's upper or lower range state."""

    def __init__(self, period: int, range_width: float) -> None:
        if period <= 0:
            raise ValueError("Period must be positive")
        if range_width < 0.0:
            raise ValueError("Range width cannot be negative")
        self.range_width = range_width
        self.half_ema = BorsermanEma(period / 2.0)
        self.full_ema = BorsermanEma(float(period))
        self.outer_ema = BorsermanEma(math.sqrt(period))
        self.ehma = 0.0

    def update(self, close: float) -> str | None:
        """Return LONG above the upper range, SHORT below the lower range, else None."""
        half = self.half_ema.update(close)
        full = self.full_ema.update(close)
        self.ehma = self.outer_ema.update(2.0 * half - full)
        upper = self.ehma * (1.0 + self.range_width)
        lower = self.ehma * (1.0 - self.range_width)
        if close > upper:
            return "LONG"
        if close < lower:
            return "SHORT"
        return None


def position_action(position_type: str, range_state: str, current_side: str) -> str | None:
    """Return LONG, SHORT, CLOSE, or None for the source's position-mode rules."""
    if position_type == "Long":
        if range_state == "LONG" and current_side != "LONG":
            return "LONG"
        if range_state == "SHORT" and current_side == "LONG":
            return "CLOSE"
        return None
    if position_type == "Short":
        if range_state == "SHORT" and current_side != "SHORT":
            return "SHORT"
        if range_state == "LONG" and current_side == "SHORT":
            return "CLOSE"
        return None
    if position_type == "Both":
        return None if range_state == current_side else range_state
    raise ValueError(f"Unsupported position type: {position_type}")


class EhmaRangeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 362103 execution configuration for completed daily bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    position_type: str = "Both"
    period: PositiveInt = 180
    range_width: float = 0.02
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 240
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00006113
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.6e-05


class EhmaRangeStrategy(Strategy):
    """Trade the EHMA range states from FMZ 362103 at each daily bar close.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. In Both mode an opposite range state closes the open
    position reduce-only first and defers the new entry until on_position_closed
    proves the account flat with no pending orders. The added stop_loss_pct loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replacing the fixed
    quantity), close-then-open reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EhmaRangeStrategyConfig) -> None:
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        if config.position_type not in {"Both", "Long", "Short"}:
            raise ValueError(f"Unsupported position type: {config.position_type}")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("Input bar interval must match signal_bar_spec")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> EhmaRangeSignal:
        """Return fresh recursive indicator state for startup and engine resets."""
        return EhmaRangeSignal(self.config.period, self.config.range_width)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        range_state = self.signal.update(bar.close.as_double())
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if range_state is not None and not self._has_pending_orders():
            self._apply_range_state(
                range_state, bar.close.as_double(), is_long=is_long, is_short=is_short,
            )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _apply_range_state(
        self, range_state: str, close: float, *, is_long: bool, is_short: bool,
    ) -> None:
        """Enter, reverse, or close according to the configured FMZ position mode."""
        current_side = "LONG" if is_long else ("SHORT" if is_short else "FLAT")
        action = position_action(self.config.position_type, range_state, current_side)
        if action is None:
            return
        if action == "CLOSE":
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        side = OrderSide.BUY if action == "LONG" else OrderSide.SELL
        if current_side == action:
            return
        if current_side != "FLAT":
            # Reverse by closing first; the entry opens only once flat with nothing pending.
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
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
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
