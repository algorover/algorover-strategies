from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-crossover-risk-management"


class EmaCrossoverRiskManagementConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 21
    slow_period: PositiveInt = 50
    stop_loss_ticks: PositiveInt = 40
    take_profit_ticks: PositiveInt = 80
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.012


class EmaCrossoverRiskManagement(Strategy):
    """Trade dual-EMA crossovers with fixed-tick stop and target levels.

    Pine calculates each exit from the signal bar close. The stored levels keep
    that behavior even when the market entry fills on a later engine event.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` 0.01 replaces the source 1% of account
    equity). Reversals close reduce-only first and open in ``on_position_closed`` only when
    flat with nothing pending. Stop/target hits cancel open orders and latch a reduce-only
    close until flat. A position found without stored levels (e.g. after a restart) has its
    levels rebuilt from the cached ``avg_px_open`` with the preset tick distances; a net
    position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart level rebuild and
    exit latch.
    """

    def __init__(self, config: EmaCrossoverRiskManagementConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_period))
        self._slow = ExponentialMovingAverage(int(config.slow_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._pending_entry_side: OrderSide | None = None
        self._pending_signal_close: float | None = None
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._advance(bar, trade=True)
        # A deferred reversal belongs to the bar that produced it only.
        self._clear_pending_entry()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            self._ensure_levels(is_long=is_long)

        if self._exit_pending or self._risk_exit_triggered(bar, is_long=is_long, is_short=is_short):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not long_signal and not short_signal:
            return
        if long_signal and short_signal:
            return

        side = OrderSide.BUY if long_signal else OrderSide.SELL
        signal_close = bar.close.as_double()
        same_direction = (long_signal and is_long) or (short_signal and is_short)
        if same_direction or self._has_pending():
            return
        if in_position:
            self._pending_entry_side = side
            self._pending_signal_close = signal_close
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, signal_close)

    def on_position_closed(self, event) -> None:
        """Submit a deferred reversal only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        signal_close = self._pending_signal_close
        self._clear_pending_entry()
        if self._is_flat():
            self._stop_price = None
            self._target_price = None
        if (
            side is None
            or signal_close is None
            or self._exit_pending
            or not self._is_flat()
            or self._has_pending()
        ):
            return
        self._enter(side, signal_close)

    def _ensure_levels(self, *, is_long: bool) -> None:
        """Rebuild missing stop/target levels from the actual average entry price."""
        if self._stop_price is not None and self._target_price is not None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        self._stop_price, self._target_price = self._exit_prices(
            entry,
            self.instrument.price_increment.as_double(),
            OrderSide.BUY if is_long else OrderSide.SELL,
            int(self.config.stop_loss_ticks),
            int(self.config.take_profit_ticks),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_pending_entry()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._stop_price = None
        self._target_price = None
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        current_fast = float(self._fast.value)
        current_slow = float(self._slow.value)
        signal = (False, False)
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and previous_fast is not None
            and previous_slow is not None
        ):
            signal = self._cross_signal(
                previous_fast,
                previous_slow,
                current_fast,
                current_slow,
            )
        if self._fast.initialized and self._slow.initialized:
            self._previous_fast = current_fast
            self._previous_slow = current_slow
        return signal

    @staticmethod
    def _cross_signal(
        previous_fast: float,
        previous_slow: float,
        current_fast: float,
        current_slow: float,
    ) -> tuple[bool, bool]:
        """Return ``(cross_over, cross_under)`` using Pine crossover rules."""
        return (
            previous_fast <= previous_slow and current_fast > current_slow,
            previous_fast >= previous_slow and current_fast < current_slow,
        )

    @staticmethod
    def _exit_prices(
        signal_close: float,
        tick_size: float,
        side: OrderSide,
        stop_loss_ticks: int,
        take_profit_ticks: int,
    ) -> tuple[float, float]:
        """Return the source stop and target derived from the signal close."""
        if side == OrderSide.BUY:
            return (
                signal_close - stop_loss_ticks * tick_size,
                signal_close + take_profit_ticks * tick_size,
            )
        return (
            signal_close + stop_loss_ticks * tick_size,
            signal_close - take_profit_ticks * tick_size,
        )

    def _risk_exit_triggered(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._stop_price is None or self._target_price is None:
            return False
        if is_long:
            return (
                bar.low.as_double() <= self._stop_price
                or bar.high.as_double() >= self._target_price
            )
        if is_short:
            return (
                bar.high.as_double() >= self._stop_price
                or bar.low.as_double() <= self._target_price
            )
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, signal_close: float) -> None:
        if self.instrument is None or self._has_pending():
            return
        quantity = self._qty(signal_close)
        if quantity is None:
            return
        tick_size = self.instrument.price_increment.as_double()
        self._stop_price, self._target_price = self._exit_prices(
            signal_close,
            tick_size,
            side,
            int(self.config.stop_loss_ticks),
            int(self.config.take_profit_ticks),
        )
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

    def _clear_pending_entry(self) -> None:
        self._pending_entry_side = None
        self._pending_signal_close = None

    def on_stop(self) -> None:
        self._clear_pending_entry()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._stop_price = None
        self._target_price = None
        self._exit_pending = False
        self._clear_pending_entry()
