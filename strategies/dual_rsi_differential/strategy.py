from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-rsi-differential"

TradingDirection = Literal["Long", "Short", "Both"]
TpSlCondition = Literal["TP", "SL", "Both", "None"]
SignalSide = Literal[-1, 0, 1]


def differential_signal(
    rsi_short: float,
    rsi_long: float,
    level: float,
) -> SignalSide:
    """Return 1 below the negative level, -1 above the positive level, or 0."""
    difference = rsi_long - rsi_short
    if difference < -level:
        return 1
    if difference > level:
        return -1
    return 0


def risk_exit_triggered(
    *,
    side: SignalSide,
    reference_price: float,
    high: float,
    low: float,
    condition: TpSlCondition,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> bool:
    """Return whether a bar touches an enabled source take-profit or stop-loss level."""
    if side == 0 or reference_price <= 0.0 or condition == "None":
        return False
    take_profit_enabled = condition in ("TP", "Both")
    stop_loss_enabled = condition in ("SL", "Both")
    if side == 1:
        take_profit = high >= reference_price * (1.0 + take_profit_pct / 100.0)
        stop_loss = low <= reference_price * (1.0 - stop_loss_pct / 100.0)
    else:
        take_profit = low <= reference_price * (1.0 - take_profit_pct / 100.0)
        stop_loss = high >= reference_price * (1.0 + stop_loss_pct / 100.0)
    return (take_profit_enabled and take_profit) or (stop_loss_enabled and stop_loss)


class DualRsiDifferentialStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ 451490 daily-bar defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    length_short: PositiveInt = 21
    length_long: PositiveInt = 42
    rsi_diff_level: PositiveFloat = 5.0
    trade_direction: TradingDirection = "Both"
    use_hold_days: bool = True
    hold_days: PositiveInt = 5
    tpsl_condition: TpSlCondition = "None"
    take_profit_pct: PositiveFloat = 15.0
    stop_loss_pct: PositiveFloat = 10.0
    hard_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186018
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0022322


class DualRsiDifferentialStrategy(Strategy):
    """Trade the difference between long and short Wilder RSI values on daily bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. Source exits (hold days, opposite signal, optional TP/SL)
    close reduce-only. The added always-on ``hard_stop_loss_pct`` loss exit (not in the
    source) closes when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    hard_stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualRsiDifferentialStrategyConfig) -> None:
        super().__init__(config)
        if config.length_short >= config.length_long:
            raise ValueError("length_short must be less than length_long")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.hard_stop_loss_pct < 100:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi_short = RelativeStrengthIndex(
            config.length_short,
            ma_type=MovingAverageType.WILDER,
        )
        self.rsi_long = RelativeStrengthIndex(
            config.length_long,
            ma_type=MovingAverageType.WILDER,
        )
        self._last_long_signal_ns: int | None = None
        self._last_short_signal_ns: int | None = None
        self._exit_reference_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[SignalSide, float] | None = None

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
        self.rsi_short.update_raw(close)
        self.rsi_long.update_raw(close)
        if not self.rsi_short.initialized or not self.rsi_long.initialized:
            return

        signal = differential_signal(
            self.rsi_short.value * 100.0,
            self.rsi_long.value * 100.0,
            float(self.config.rsi_diff_level),
        )
        if signal == 1:
            self._last_long_signal_ns = bar.ts_event
        elif signal == -1:
            self._last_short_signal_ns = bar.ts_event
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        current_side = self._current_side()
        in_position = current_side != 0
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=current_side == 1,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            current_side = 0
        if self._has_pending():
            return

        if self._risk_exit_required(bar, current_side):
            self._close_position()
            return

        target = self._permitted_target(signal)
        if target != 0 and target != current_side:
            if current_side != 0:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (target, close)
                self._close_position()
                return
            self._enter(target, close)
            return
        if current_side != 0 and self._source_exit_required(current_side, signal, bar.ts_event):
            self._close_position()
            return
        if current_side != 0:
            # Pine refreshes its absolute exit prices from each completed bar close.
            self._exit_reference_price = close

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(target, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self._close_position()
            return True
        if self._has_pending():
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
        pct = float(self.config.hard_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _close_position(self) -> None:
        self._exit_reference_price = None
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _permitted_target(self, signal: SignalSide) -> SignalSide:
        if signal == 1 and self.config.trade_direction in ("Long", "Both"):
            return 1
        if signal == -1 and self.config.trade_direction in ("Short", "Both"):
            return -1
        return 0

    def _source_exit_required(
        self,
        current_side: SignalSide,
        signal: SignalSide,
        timestamp_ns: int,
    ) -> bool:
        if signal == -current_side:
            return True
        if not self.config.use_hold_days:
            return False
        last_signal_ns = (
            self._last_long_signal_ns if current_side == 1 else self._last_short_signal_ns
        )
        if last_signal_ns is None:
            return False
        hold_ns = int(self.config.hold_days) * 86_400_000_000_000
        return timestamp_ns - last_signal_ns >= hold_ns

    def _risk_exit_required(self, bar: Bar, current_side: SignalSide) -> bool:
        if self._exit_reference_price is None:
            return False
        return risk_exit_triggered(
            side=current_side,
            reference_price=self._exit_reference_price,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            condition=self.config.tpsl_condition,
            take_profit_pct=float(self.config.take_profit_pct),
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, target: SignalSide, reference_price: float) -> None:
        """Submit one managed-size market entry; never adds to an open position."""
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._exit_reference_price = reference_price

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi_short.reset()
        self.rsi_long.reset()
        self._last_long_signal_ns = None
        self._last_short_signal_ns = None
        self._exit_reference_price = None
        self._exit_pending = False
        self._deferred_entry = None
