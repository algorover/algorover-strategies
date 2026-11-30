from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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


STRATEGY_SLUG = "eight-day-extended-run"

@dataclass(frozen=True)
class SignalDecision:
    """Return one entry side and the independent timed-exit conditions."""

    entry_side: str | None
    exit_long: bool
    exit_short: bool


class ExtendedRunSignal:
    """Reproduce Pine `sma` and `barssince` state at bar close."""

    def __init__(self, sma_period: int, extended_run_bars: int, hold_bars: int) -> None:
        if sma_period <= 0:
            raise ValueError("SMA period must be positive")
        if extended_run_bars <= 0:
            raise ValueError("Extended run bars must be positive")
        if hold_bars <= 0:
            raise ValueError("Hold bars must be positive")
        self.closes: deque[float] = deque(maxlen=sma_period)
        self.sma_period = sma_period
        self.extended_run_bars = extended_run_bars
        self.hold_bars = hold_bars
        self.bars_since_below: int | None = None
        self.bars_since_above: int | None = None
        self.bars_since_long_signal: int | None = None
        self.bars_since_short_signal: int | None = None
        self.previous_trigger_buy = False
        self.previous_trigger_sell = False

    @staticmethod
    def _advance(counter: int | None, condition: bool) -> int | None:
        if condition:
            return 0
        return None if counter is None else counter + 1

    def update(self, close: float) -> SignalDecision:
        """Return the source decision after consuming one completed bar."""
        self.closes.append(close)
        trend_up = False
        trend_down = False
        if len(self.closes) == self.sma_period:
            average = sum(self.closes) / self.sma_period
            trend_up = close > average
            trend_down = close < average

        long_signal = self.previous_trigger_buy and trend_down
        short_signal = self.previous_trigger_sell and trend_up
        self.bars_since_long_signal = self._advance(self.bars_since_long_signal, long_signal)
        self.bars_since_short_signal = self._advance(self.bars_since_short_signal, short_signal)

        if len(self.closes) == self.sma_period:
            self.bars_since_below = self._advance(self.bars_since_below, trend_down)
            self.bars_since_above = self._advance(self.bars_since_above, trend_up)
        self.previous_trigger_buy = (
            self.bars_since_below is not None and self.bars_since_below > self.extended_run_bars
        )
        self.previous_trigger_sell = (
            self.bars_since_above is not None and self.bars_since_above > self.extended_run_bars
        )

        entry_side = "LONG" if long_signal else "SHORT" if short_signal else None
        return SignalDecision(
            entry_side=entry_side,
            exit_long=(
                self.bars_since_long_signal is not None
                and self.bars_since_long_signal > self.hold_bars
            ),
            exit_short=(
                self.bars_since_short_signal is not None
                and self.bars_since_short_signal > self.hold_bars
            ),
        )


class EightDayExtendedRunStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 435852 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 5
    extended_run_bars: PositiveInt = 8
    hold_bars: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.06392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767


class EightDayExtendedRunStrategy(Strategy):
    """Trade the first pullback after an extended run around a five-bar SMA.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry signal closes the open position
    reduce-only first and defers the new entry until on_position_closed proves the
    account flat with no pending orders (no doubled reversal order). The source
    bar-count exits are kept; the added stop_loss_pct loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replacing the fixed
    quantity), close-then-open reversal, stop_loss_pct loss exit, exit latch and a
    reduce-only close on stop.
    """

    def __init__(self, config: EightDayExtendedRunStrategyConfig) -> None:
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = ExtendedRunSignal(
            sma_period=config.sma_period,
            extended_run_bars=config.extended_run_bars,
            hold_bars=config.hold_bars,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        decision = self.signal.update(bar.close.as_double())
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
        if self._has_pending_orders():
            return
        if decision.entry_side is not None:
            self._enter_or_reverse(
                decision.entry_side, bar.close.as_double(), is_long=is_long, is_short=is_short,
            )
        elif (decision.exit_long and is_long) or (decision.exit_short and is_short):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_or_reverse(
        self, side: str, close: float, *, is_long: bool, is_short: bool,
    ) -> None:
        """Ignore same-side entries; reverse by closing first and opening once flat."""
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        order_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (order_side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(order_side, close)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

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
