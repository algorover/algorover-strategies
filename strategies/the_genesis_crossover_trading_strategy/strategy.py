from __future__ import annotations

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


STRATEGY_SLUG = "the-genesis-crossover-trading-strategy"


class GenesisCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 20
    slow_ema_length: PositiveInt = 50
    profit_ticks: PositiveInt = 10
    loss_ticks: PositiveInt = 2
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0223221


class GenesisCrossover(Strategy):
    """Trade EMA crossovers with the source strategy's asymmetric exits.

    The Pine source opens long when EMA(20) crosses above EMA(50) and opens
    short on the inverse cross. Its long exit refers to ``Long`` while the
    entry ID is ``long``. Pine IDs are case-sensitive, so the 10-tick target
    and 2-tick stop are attached only to the matching ``short`` entry.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source fixed
    ``order_quantity`` 1 ETH maps to ``order_fraction`` at the benchmark-window median
    close). A reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    short tick exits are kept; the added ``stop_loss_pct`` loss exit (not in the source)
    closes either side reduce-only when a completed bar breaches the percentage from the
    actual average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: GenesisCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._short_entry_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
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
                self._short_entry_price = None
                self._advance(close)
                return
            is_long = is_short = in_position = False
        if is_short:
            self._capture_short_entry_price()
            if self._short_exit_hit(bar):
                self.close_all_positions(iid, reduce_only=True)
                return
        else:
            self._short_entry_price = None
        long_signal, short_signal = self._advance(close)
        if self._has_pending() or (not long_signal and not short_signal):
            return
        side = None
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the old side reduce-only first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, close: float) -> tuple[bool, bool]:
        previous_fast = self._prev_fast
        previous_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return False, False

        current_fast = float(self._fast.value)
        current_slow = float(self._slow.value)
        signals = self._cross_signals(
            previous_fast,
            previous_slow,
            current_fast,
            current_slow,
        )
        self._prev_fast = current_fast
        self._prev_slow = current_slow
        return signals

    @staticmethod
    def _cross_signals(
        previous_fast: float | None,
        previous_slow: float | None,
        current_fast: float,
        current_slow: float,
    ) -> tuple[bool, bool]:
        """Return ``(long_signal, short_signal)`` for one completed bar."""
        if previous_fast is None or previous_slow is None:
            return False, False
        long_signal = previous_fast <= previous_slow and current_fast > current_slow
        short_signal = previous_fast >= previous_slow and current_fast < current_slow
        return long_signal, short_signal

    @staticmethod
    def _short_exit_levels(
        entry_price: float,
        tick_size: float,
        profit_ticks: int,
        loss_ticks: int,
    ) -> tuple[float, float]:
        """Return ``(take_profit, stop_loss)`` prices for a short position."""
        return (
            entry_price - profit_ticks * tick_size,
            entry_price + loss_ticks * tick_size,
        )

    def _capture_short_entry_price(self) -> None:
        if self._short_entry_price is not None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            self._short_entry_price = float(positions[0].avg_px_open)

    def _short_exit_hit(self, bar: Bar) -> bool:
        if self._short_entry_price is None or self.instrument is None:
            return False
        take_profit, stop_loss = self._short_exit_levels(
            self._short_entry_price,
            self.instrument.price_increment.as_double(),
            int(self.config.profit_ticks),
            int(self.config.loss_ticks),
        )
        return bar.low.as_double() <= take_profit or bar.high.as_double() >= stop_loss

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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._short_entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
