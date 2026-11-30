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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "multi-target-ema-cross-tp-long"


class MultiTargetEmaCrossTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 68
    stop_loss_pct: PositiveFloat = 7.0
    take_profit_1_pct: PositiveFloat = 5.0
    take_profit_2_pct: PositiveFloat = 10.0
    take_profit_3_pct: PositiveFloat = 15.0
    trade_delay_hours: PositiveInt = 8
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiTargetEmaCrossTpLong(Strategy):
    """EMA cross long with triple percent take-profits and stop.

    FMZ index 4314 (Multi-Target-EMA-Crossover-Trend-Following-Strategy.md).
    Long on close crossing EMA up or down (Pine triggers both with ``strategy.long``);
    brackets from entry EMA at 5/10/15% partial take-profits and 7% stop. Source
    ``period: 2d`` → ``1-DAY-LAST-EXTERNAL`` (Binance no 2d); EMA length 34→68 by TF
    ratio. Limit-at-EMA entry approximated with market on signal bar. Pine long-term
    hold block references a missing entry id and is omitted.
    2026-08-19: partial take-profits close one-third of entry qty, not remaining size.

    Managed runtime (Strategy Refactor V3): one long position sized by
    ``capital_fraction_decision`` against the Runtime exposure snapshot. The source
    stop (``stop_loss_pct`` below the entry EMA) now cancels open orders and latches
    reduce-only closing until flat, with no entry on that path. After a restart an
    open long without recorded bracket state rebuilds stop and targets from the
    actual ``avg_px_open``; a net long without a strategy position record is closed.
    """

    def __init__(self, config: MultiTargetEmaCrossTpLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_close = 0.0
        self._prev_ema = 0.0
        self._last_trade_ns: int | None = None
        self._entry_price = 0.0
        self._entry_qty = 0.0
        self._stop_price = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._tp3 = 0.0
        self._tp_hits = 0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)

        if self._exit_pending or (is_long and self._stop_required(low)):
            self._advance(bar, trade=False)  # keep EMA/cross state current
            self._latch_exit(not self.portfolio.is_flat(trade_id))
            return
        if is_long:
            self._check_partial_tp(high, low)

        entry_sig = self._advance(bar, trade=True)
        if entry_sig and not is_long and not self._has_pending() and self._can_trade(bar.ts_event):
            self._set_levels(float(self._ema.value))
            self._last_trade_ns = bar.ts_event
            self._enter(close)

    def _stop_required(self, low: float) -> bool:
        """Source stop below the entry EMA; rebuilt from avg_px_open after a restart."""
        if self._entry_price <= 0.0 and not self._restore_levels():
            return True
        return low <= self._stop_price

    def _restore_levels(self) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        avg = float(positions[0].avg_px_open)
        self._set_levels(avg)
        self._entry_qty = float(positions[0].quantity)
        return True

    def _set_levels(self, anchor: float) -> None:
        self._entry_price = anchor
        self._stop_price = anchor * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        self._tp1 = anchor * (1.0 + float(self.config.take_profit_1_pct) / 100.0)
        self._tp2 = anchor * (1.0 + float(self.config.take_profit_2_pct) / 100.0)
        self._tp3 = anchor * (1.0 + float(self.config.take_profit_3_pct) / 100.0)
        self._tp_hits = 0

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self._close_all()
        elif not self._has_pending():
            self._exit_pending = False

    def _can_trade(self, ts_event: int) -> bool:
        if self._last_trade_ns is None:
            return True
        delay_ns = int(self.config.trade_delay_hours) * 3_600_000_000_000
        return ts_event - self._last_trade_ns > delay_ns

    def _check_partial_tp(self, high: float, low: float) -> None:
        targets = (self._tp1, self._tp2, self._tp3)
        while self._tp_hits < 3 and high >= targets[self._tp_hits]:
            self._partial_close_one_third()
            self._tp_hits += 1

    def _partial_close_one_third(self) -> None:
        if self._entry_qty <= 0.0 or self.instrument is None:
            return
        raw = self._entry_qty / 3.0
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _close_all(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self._entry_qty = 0.0
        self._stop_price = 0.0
        self._tp_hits = 0

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._ema.update_raw(close)
        if not self._ema.initialized:
            return False
        ema_val = float(self._ema.value)
        cross_up = _crossed_over(self._prev_close, self._prev_ema, close, ema_val)
        cross_dn = _crossed_under(self._prev_close, self._prev_ema, close, ema_val)
        self._prev_close, self._prev_ema = close, ema_val
        if not trade:
            return False
        return cross_up or cross_dn

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            self._entry_price = 0.0
            self._entry_qty = 0.0
        else:
            self._entry_qty = float(quantity)
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._ema.reset()
        self._prev_close = 0.0
        self._prev_ema = 0.0
        self._last_trade_ns = None
        self._entry_price = 0.0
        self._entry_qty = 0.0
        self._stop_price = 0.0
        self._tp_hits = 0
