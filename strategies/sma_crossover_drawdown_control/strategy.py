from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-crossover-drawdown-control"


class SmaCrossoverDrawdownControlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 14
    slow_length: PositiveInt = 28
    min_drawdown_pct: PositiveFloat = 3.0
    max_drawdown_pct: PositiveFloat = 40.0
    warmup_days: PositiveInt = 35
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0643
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0772


class SmaCrossoverDrawdownControl(Strategy):
    """Trade SMA crossovers and permanently stop entries at the equity drawdown limit.

    The FMZ source opens long on an SMA(14)/SMA(28) upward crossover and short on
    the inverse crossover. Its drawdown switch blocks future entries without
    liquidating the position that was already open when the limit was reached.

    Strategy Refactor V3 (2026-09-26): the source fixed 0.01 BTC order is mapped to
    ``leverage x order_fraction`` of initial capital (median daily BTCUSDT close 64319.05
    over the benchmark window 2026-06-13..2026-09-10) and every opening order goes through
    the shared managed capital-fraction decision with the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. The drawdown switch still only
    blocks entries; the added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: SmaCrossoverDrawdownControlConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.min_drawdown_pct > 100.0:
            raise ValueError("min_drawdown_pct must be <= 100")
        if config.max_drawdown_pct > 100.0:
            raise ValueError("max_drawdown_pct must be <= 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_drawdown_pct < 0.1 or config.min_drawdown_pct < 0.1:
            raise ValueError("drawdown percentages must be >= 0.1")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._equity_peak: float | None = None
        self._equity_trough: float | None = None
        self._previous_trough: float | None = None
        self._in_drawdown = False
        self._entries_stopped = False
        self._completed_cycles: list[dict[str, float]] = []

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        self._update_account_drawdown()
        long_signal, short_signal = self._advance(bar.close.as_double())
        if self._entries_stopped:
            # Source: the drawdown switch blocks entries and signal flips, not open positions.
            return None
        return {"long": long_signal, "short": short_signal, "exit_long": False, "exit_short": False}

    def _advance(self, close: float) -> tuple[bool, bool]:
        """Update both averages and return ``(long_signal, short_signal)``."""
        previous_fast = self._prev_fast
        previous_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_signal = short_signal = False
        if self._fast.initialized and self._slow.initialized:
            fast_value = float(self._fast.value)
            slow_value = float(self._slow.value)
            if previous_fast is not None and previous_slow is not None:
                long_signal = previous_fast <= previous_slow and fast_value > slow_value
                short_signal = previous_fast >= previous_slow and fast_value < slow_value
            self._prev_fast = fast_value
            self._prev_slow = slow_value
        return long_signal, short_signal

    def _update_account_drawdown(self) -> None:
        assert self.instrument is not None
        equity_by_currency = self.portfolio.equity(venue=self.config.instrument_id.venue)
        equity = equity_by_currency.get(self.instrument.settlement_currency)
        if equity is not None:
            self._update_drawdown(equity.as_double())

    def _update_drawdown(self, equity: float) -> None:
        """Advance the persistent peak/trough state using one account-equity value."""
        if self._equity_peak is None:
            self._equity_peak = equity
            self._previous_trough = equity
            return

        if equity > self._equity_peak:
            if self._in_drawdown and self._equity_trough is not None:
                drawdown_pct = (self._equity_peak - self._equity_trough) / self._equity_peak * 100.0
                if drawdown_pct > self.config.min_drawdown_pct:
                    previous_trough = self._previous_trough or self._equity_peak
                    run_up_pct = (self._equity_peak - previous_trough) / previous_trough * 100.0
                    # Each item mirrors the numeric fields in one FMZ cycle-table row.
                    self._completed_cycles.append(
                        {"run_up_pct": run_up_pct, "drawdown_pct": drawdown_pct},
                    )
                self._previous_trough = self._equity_trough
            self._equity_peak = equity
            self._equity_trough = None
            self._in_drawdown = False
        elif equity < self._equity_peak:
            self._equity_trough = (
                equity if self._equity_trough is None else min(self._equity_trough, equity)
            )
            self._in_drawdown = True

        if self._equity_trough is not None:
            drawdown_pct = (self._equity_peak - self._equity_trough) / self._equity_peak * 100.0
            if drawdown_pct >= self.config.max_drawdown_pct:
                self._entries_stopped = True

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._equity_peak = None
        self._equity_trough = None
        self._previous_trough = None
        self._in_drawdown = False
        self._entries_stopped = False
        self._completed_cycles.clear()
        self._exit_pending = False
        self._deferred_entry = None
