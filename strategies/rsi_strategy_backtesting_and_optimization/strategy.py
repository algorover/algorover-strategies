from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-strategy-backtesting-and-optimization"


def entry_direction(rsi: float, trigger: float, cooling_down: bool) -> int:
    """Return 1 for long, -1 for short, or 0 for no source entry."""
    if cooling_down:
        return 0
    if rsi <= trigger:
        return 1
    if rsi >= 100.0 - trigger:
        return -1
    return 0


def bracket_levels(
    entry_reference: float,
    stop_loss_fraction: float,
    take_profit_fraction: float,
) -> tuple[float, float, float, float]:
    """Return long stop/limit and short stop/limit levels in that order."""
    return (
        entry_reference * (1.0 - stop_loss_fraction),
        entry_reference * (1.0 + take_profit_fraction),
        entry_reference * (1.0 + stop_loss_fraction),
        entry_reference * (1.0 - take_profit_fraction),
    )


def exit_reason(
    *,
    position_direction: int,
    rsi: float,
    high: float,
    low: float,
    close: float,
    entry_reference: float,
    stop_rsi_top: float,
    stop_rsi_bottom: float,
    stop_loss_fraction: float,
    take_profit_fraction: float,
) -> str | None:
    """Return the first representable FMZ exit reason for the completed bar."""
    long_stop, long_limit, short_stop, short_limit = bracket_levels(
        entry_reference,
        stop_loss_fraction,
        take_profit_fraction,
    )
    if position_direction > 0:
        if low <= long_stop:
            return "stop_loss"
        if high >= long_limit or close >= long_limit:
            return "take_profit"
        if rsi >= stop_rsi_top:
            return "rsi_top"
    elif position_direction < 0:
        if high >= short_stop:
            return "stop_loss"
        # The close formula is copied from the FMZ short-side manual exit.
        if low <= short_limit or (entry_reference - close) / close >= take_profit_fraction:
            return "take_profit"
        if rsi <= stop_rsi_bottom:
            return "rsi_bottom"
    return None


class RsiBacktestingOptimizationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 431668."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    rsi_trigger: PositiveFloat = 20.0
    stop_rsi_top: PositiveFloat = 70.0
    stop_rsi_bottom: PositiveFloat = 30.0
    stop_loss_fraction: PositiveFloat = 0.03
    take_profit_fraction: PositiveFloat = 0.01
    cooldown_bars: PositiveInt = 24
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.06


class RsiBacktestingOptimizationStrategy(Strategy):
    """Bidirectional RSI extreme strategy with quote-value entries and loss cooldown.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed
    50000 USDT ``order_quote_amount`` at venue leverage 10 maps to ``order_fraction``
    0.05 of initial_capital x leverage. Exits are measured from the actual average fill
    (``avg_px_open``) instead of the signal close, so they survive a restart; a position
    without a strategy record is closed. The percent stop latches: cancel open orders
    and close reduce-only until actually flat with nothing pending, with no entry on
    that path. The source reversal after a profitable exit opens only in
    ``on_position_closed`` once the account is flat with no pending orders.
    """

    def __init__(self, config: RsiBacktestingOptimizationConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_loss_fraction < 1.0:
            raise ValueError("stop_loss_fraction must be at least 0.0001 and below 1")
        if not 0.0001 <= config.take_profit_fraction < 1.0:
            raise ValueError("take_profit_fraction must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self._exit_pending = False
        self._cooldown_remaining = 0
        self._pending_reversal = 0
        self._latest_close = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        self._latest_close = close
        self.rsi.update_raw(close)
        direction = self._position_direction() if allow_orders else 0
        if allow_orders and self._exit_pending:
            if self._latch_exit(direction != 0):
                return
            direction = 0
        if not self.rsi.initialized:
            return
        current_rsi = self.rsi.value * 100.0

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
        cooling_down = self._cooldown_remaining > 0
        desired_entry = entry_direction(current_rsi, self.config.rsi_trigger, cooling_down)
        if not allow_orders:
            return

        if direction != 0:
            entry = self._entry_price()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                self._latch_exit(True)
                return
            reason = exit_reason(
                position_direction=direction,
                rsi=current_rsi,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=close,
                entry_reference=entry,
                stop_rsi_top=self.config.stop_rsi_top,
                stop_rsi_bottom=self.config.stop_rsi_bottom,
                stop_loss_fraction=self.config.stop_loss_fraction,
                take_profit_fraction=self.config.take_profit_fraction,
            )
            if reason == "stop_loss":
                self._latch_exit(True)
            elif reason is not None and not self._has_pending():
                if desired_entry == -direction:
                    self._pending_reversal = desired_entry
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if desired_entry != 0 and not self._has_pending():
            self._submit_entry(desired_entry, close)

    def _position_direction(self) -> int:
        """Return the current net position direction for the configured market."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_entry(self, direction: int, reference_close: float) -> None:
        """Submit one market entry sized by the managed capital-fraction decision."""
        quantity = self._qty(reference_close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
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

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        """Apply the source loss cooldown and complete any requested reversal once flat."""
        if event.instrument_id != self.config.instrument_id:
            return
        if event.realized_pnl.as_double() < 0.0:
            self._cooldown_remaining = self.config.cooldown_bars
            self._pending_reversal = 0
        pending_reversal = self._pending_reversal
        self._pending_reversal = 0
        if pending_reversal == 0 or self._latest_close <= 0.0:
            return
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(pending_reversal, self._latest_close)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._exit_pending = False
        self._cooldown_remaining = 0
        self._pending_reversal = 0
        self._latest_close = 0.0
