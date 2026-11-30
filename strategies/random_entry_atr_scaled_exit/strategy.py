from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "random-entry-atr-scaled-exit"


class RandomEntryAtrScaledExitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    take_profit_atr_mult: PositiveFloat = 0.8
    stop_loss_atr_mult: PositiveFloat = 1.2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RandomEntryAtrScaledExit(Strategy):
    """Pseudo-random entry with ATR-scaled partial take-profits and stop.

    FMZ index 3689 (Compound-Stop-Loss-and-Take-Profit-Strategy-Based-on-Random-Entry.md).
    Long when entry roll == 11, short when == 13; optional random exit when exit roll == 22.
    Three scaled TP levels at 1x/2x/3x ``take_profit_atr_mult * ATR`` with stop ratcheting
    after partials; Pine used three separate entries — NETTING uses one position with staged
    reduce-only partial closes. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): the single opening order goes only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (replacing the ``notional_fraction`` balance allocation); entries only when flat,
    no adds. Partial take-profits size from the actual position and are reduce-only.
    The entry-time ATR stop (ratcheted after partials) is the loss exit; every full exit
    latches (cancel open orders, keep closing reduce-only until flat with nothing
    pending). An open position without local trade state (for example after a restart,
    when the entry-time ATR is unknown) is closed through the same latch.
    """

    _MOD = 2_147_483_647

    def __init__(self, config: RandomEntryAtrScaledExitConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_atr_mult < 0.1:
            raise ValueError("stop_loss_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_length))
        self._entry_roll = 1.0
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp_atr = 0.0
        self._tp1_done = False
        self._tp2_done = False
        self._is_long = False
        self._is_short = False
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self._entry_roll = float((16_708 * int(self._entry_roll) % self._MOD) % 17)
        exit_roll = (16_708 * int(bar.ts_event) % self._MOD) % 17
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        in_position = False
        if trade:
            in_position = not self._is_flat()
            if self._exit_pending:
                if self._latch_exit(in_position):
                    return
                in_position = False
            elif in_position and not (self._is_long or self._is_short):
                # Restart without trade state: the entry-time ATR stop is unknown, so exit.
                self._latch_exit(True)
                return
        if not self._atr.initialized:
            return

        sl_atr = float(self._atr.value) * float(self.config.stop_loss_atr_mult)
        tp_atr = float(self._atr.value) * float(self.config.take_profit_atr_mult)

        if trade and self._has_pending():
            return

        if trade and (self._is_long or self._is_short):
            self._manage_position(close, exit_roll)
            return

        if not trade or in_position:
            return

        long_cond = int(self._entry_roll) == 11 and not self._is_long and not self._is_short
        short_cond = int(self._entry_roll) == 13 and not self._is_short and not self._is_long
        if long_cond:
            self._open(OrderSide.BUY, close, close - sl_atr, tp_atr)
        elif short_cond:
            self._open(OrderSide.SELL, close, close + sl_atr, tp_atr)

    def _open(self, side: OrderSide, price: float, stop: float, tp_atr: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._entry_price = price
        self._stop_price = stop
        self._tp_atr = tp_atr
        self._tp1_done = False
        self._tp2_done = False
        self._is_long = side == OrderSide.BUY
        self._is_short = side == OrderSide.SELL

    def _manage_position(self, close: float, exit_roll: int) -> None:
        assert self._entry_price > 0.0
        if exit_roll == 22:
            self._close_all()
            return

        if self._is_long:
            if close < self._stop_price:
                self._close_all()
                return
            if (not self._tp1_done) and close > self._entry_price + self._tp_atr:
                self._partial_close(1.0 / 3.0)
                self._tp1_done = True
                self._stop_price = close - self._tp_atr
                return
            if (not self._tp2_done) and close > self._entry_price + 2.0 * self._tp_atr:
                self._partial_close(0.5)
                self._tp2_done = True
                self._stop_price = close - self._tp_atr
                return
            if close > self._entry_price + 3.0 * self._tp_atr:
                self._close_all()
            return

        if close > self._stop_price:
            self._close_all()
            return
        if (not self._tp1_done) and close < self._entry_price - self._tp_atr:
            self._partial_close(1.0 / 3.0)
            self._tp1_done = True
            self._stop_price = close + self._tp_atr
            return
        if (not self._tp2_done) and close < self._entry_price - 2.0 * self._tp_atr:
            self._partial_close(0.5)
            self._tp2_done = True
            self._stop_price = close + self._tp_atr
            return
        if close < self._entry_price - 3.0 * self._tp_atr:
            self._close_all()

    def _partial_close(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            self._reset_position_state()
            return
        pos = positions[0]
        raw = float(pos.quantity) * fraction
        qty = self.instrument.make_qty(raw, round_down=True) if self.instrument else None
        if qty is None or qty.raw == 0:
            self._close_all()
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _close_all(self) -> None:
        self._reset_position_state()
        self._latch_exit(True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _reset_position_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp_atr = 0.0
        self._tp1_done = False
        self._tp2_done = False
        self._is_long = False
        self._is_short = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._atr.reset()
        self._entry_roll = 1.0
        self._reset_position_state()
