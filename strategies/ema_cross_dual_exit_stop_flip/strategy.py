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


def _fmz_cross_count(previous: int, fast: float, slow: float) -> int:
    """Mirror FMZ ``$.Cross(fast, slow)`` bar-count stance."""
    if fast > slow:
        return previous + 1 if previous > 0 else 1
    if fast < slow:
        return previous - 1 if previous < 0 else -1
    return previous


STRATEGY_SLUG = "ema-cross-dual-exit-stop-flip"


class EmaCrossDualExitStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 5
    slow_period: PositiveInt = 15
    enter_period: PositiveInt = 2
    exit_fast_period: PositiveInt = 7
    exit_slow_period: PositiveInt = 15
    exit_period: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class EmaCrossDualExitStopFlip(Strategy):
    """Dual EMA enter streak with separate exit EMA cross and percent stop.

    FMZ index 5169 (经典均线策略.md). Template ``$.Cross`` uses EMA pairs:
    enter when ``|Cross(fast, slow)| >= EnterPeriod`` (long if n>0, short if
    n<0); exit on opposite ``Cross(exit_fast, exit_slow)`` streak or
    ``StopLossRatio`` from entry. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces ``PositionRatio``.
    Review fix 2026-08-20: enter only from flat; no same-bar re-entry after stop.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot and are placed only from flat with nothing pending. The
    ``stop_loss_pct`` loss exit is measured from the actual average entry price
    (``avg_px_open``), so it is rebuilt after a restart; a position without a position
    record is closed. Stop exits latch (cancel open orders, keep closing) until actually
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop from avg_px_open,
    exit latch.
    """

    def __init__(self, config: EmaCrossDualExitStopFlipConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.exit_fast_period >= config.exit_slow_period:
            raise ValueError("exit_fast_period must be less than exit_slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._entry_fast = ExponentialMovingAverage(int(config.fast_period))
        self._entry_slow = ExponentialMovingAverage(int(config.slow_period))
        self._exit_fast = ExponentialMovingAverage(int(config.exit_fast_period))
        self._exit_slow = ExponentialMovingAverage(int(config.exit_slow_period))
        self._entry_cross = 0
        self._exit_cross = 0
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

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            is_long=is_long,
        )

        long_sig, short_sig, exit_long, exit_short = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if is_long and exit_long:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and exit_short:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if in_position:
            return

        close = bar.close.as_double()
        if long_sig:
            self._enter(OrderSide.BUY, close)
        elif short_sig:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        close = bar.close.as_double()
        self._entry_fast.update_raw(close)
        self._entry_slow.update_raw(close)
        self._exit_fast.update_raw(close)
        self._exit_slow.update_raw(close)
        long_sig = short_sig = exit_long = exit_short = False
        if self._entry_fast.initialized and self._entry_slow.initialized:
            self._entry_cross = _fmz_cross_count(
                self._entry_cross,
                float(self._entry_fast.value),
                float(self._entry_slow.value),
            )
        if self._exit_fast.initialized and self._exit_slow.initialized:
            self._exit_cross = _fmz_cross_count(
                self._exit_cross,
                float(self._exit_fast.value),
                float(self._exit_slow.value),
            )
        if trade and self._entry_fast.initialized and self._entry_slow.initialized:
            enter = int(self.config.enter_period)
            long_sig = self._entry_cross >= enter
            short_sig = self._entry_cross <= -enter
        if trade and self._exit_fast.initialized and self._exit_slow.initialized:
            exit_need = int(self.config.exit_period)
            exit_long = self._exit_cross <= -exit_need
            exit_short = self._exit_cross >= exit_need
        return long_sig, short_sig, exit_long, exit_short

    def _stop_hit(self, *, low: float, high: float, is_long: bool) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._entry_fast.reset()
        self._entry_slow.reset()
        self._exit_fast.reset()
        self._exit_slow.reset()
        self._entry_cross = 0
        self._exit_cross = 0
        self._exit_pending = False
