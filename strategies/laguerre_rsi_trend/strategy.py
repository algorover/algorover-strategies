"""Laguerre RSI midline crosses with EMA regime and ATR risk control."""
from __future__ import annotations
from datetime import timedelta
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "laguerre-rsi-trend"

def laguerre_direction(*, previous: float, current: float, close: float, ema: float) -> str | None:
    """Return direction only when a midline cross agrees with the EMA regime."""
    if previous <= 0.5 < current and close > ema: return "LONG"
    if previous >= 0.5 > current and close < ema: return "SHORT"
    return None

class LaguerreRsiTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gamma: PositiveFloat = 0.8
    ema_period: PositiveInt = 200
    atr_period: PositiveInt = 14
    atr_stop_multiple: PositiveFloat = 2.0
    max_hold_bars: PositiveInt = 120
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96

class LaguerreRsiTrend(Strategy):
    """Trade Laguerre RSI reversals in the completed-bar EMA200 direction.

    One position, entries only from flat with nothing pending; an opposite cross only
    closes. Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (order_fraction 0.8 at venue leverage 1). The ATR
    stop, opposite-cross exit and max-hold exit close reduce-only and latch (cancel open
    orders, keep closing) until flat with nothing pending. After a restart without a
    recorded stop, the ATR stop is rebuilt from the actual average entry price
    (``avg_px_open``); without a strategy position record or a ready ATR the position
    is closed.

    Changelog 2026-09-26: Strategy Refactor V3 completion: module-level exposure
    snapshot, max_equivalent_leverage, measured envelope, manifest slug in sizing
    events, restart stop rebuild and exit latch.
    """
    def __init__(self, config: LaguerreRsiTrendConfig) -> None:
        super().__init__(config)
        if min(config.ema_period, config.atr_period) < 4: raise ValueError("all indicator periods must be at least 4")
        if not 0.0 < config.gamma < 1.0: raise ValueError("invalid gamma")
        if config.order_fraction > config.max_total_exposure_fraction: raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0: raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.atr_stop_multiple <= 20.0: raise ValueError("atr_stop_multiple must be between 0.1 and 20")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self.l0 = self.l1 = self.l2 = self.l3 = 0.0
        self.previous: float | None = None
        self.stop_price = 0.0
        self.hold_bars = 0
        self._exit_pending = False
    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None: self.stop(); return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days)); self.subscribe_bars(self.config.bar_type)
    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type: self._update(data)
    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type: return
        ready = self.previous is not None and self.ema.initialized and self.atr.initialized
        current = self._update(bar)
        if not ready or self._pending(): self.previous = current; return
        close = bar.close.as_double(); direction = laguerre_direction(previous=self.previous, current=current, close=close, ema=self.ema.value); self.previous = current
        self._trade(bar, direction)
    def _trade(self, bar: Bar, direction: str | None) -> None:
        long = self.portfolio.is_net_long(self.config.instrument_id); short = self.portfolio.is_net_short(self.config.instrument_id)
        if long or short:
            if self.stop_price <= 0.0 and not self._exit_pending:
                self._restore_stop(long)  # restart without a recorded stop
            if self._exit_pending:
                self._latch_exit(True); return
            self.hold_bars += 1
            if (long and (bar.low.as_double() <= self.stop_price or direction == "SHORT")) or (short and (bar.high.as_double() >= self.stop_price or direction == "LONG")) or self.hold_bars >= self.config.max_hold_bars:
                self.stop_price = 0.0; self.hold_bars = 0; self._latch_exit(True)
            return
        if self._exit_pending and self._latch_exit(False): return
        if direction == "LONG": self._enter(OrderSide.BUY, bar.close.as_double())
        elif direction == "SHORT": self._enter(OrderSide.SELL, bar.close.as_double())
    def _restore_stop(self, long: bool) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0 or not self.atr.initialized:
            self._exit_pending = True; return  # cannot rebuild: exit rather than hold unprotected
        distance = self.atr.value * self.config.atr_stop_multiple
        self.stop_price = entry - distance if long else entry + distance
    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._pending():
            return True
        self._exit_pending = False
        return False

    def _update(self, bar: Bar) -> float:
        price = bar.close.as_double(); gamma = float(self.config.gamma); old0, old1, old2 = self.l0, self.l1, self.l2
        self.l0 = (1-gamma)*price + gamma*old0; self.l1 = -gamma*self.l0 + old0 + gamma*old1; self.l2 = -gamma*self.l1 + old1 + gamma*old2; self.l3 = -gamma*self.l2 + old2 + gamma*self.l3
        up = sum(max(a-b, 0.0) for a,b in ((self.l0,self.l1),(self.l1,self.l2),(self.l2,self.l3))); down = sum(max(b-a, 0.0) for a,b in ((self.l0,self.l1),(self.l1,self.l2),(self.l2,self.l3)))
        self.ema.update_raw(price); self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), price)
        return up/(up+down) if up+down else 0.5
    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        qty = self._qty(close)
        if qty is None:
            return
        self.stop_price = close-self.atr.value*self.config.atr_stop_multiple if side == OrderSide.BUY else close+self.atr.value*self.config.atr_stop_multiple; self.hold_bars = 0; self.submit_order(self.order_factory.market(self.instrument.id, side, qty))
    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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

    def _pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id); self.close_all_positions(self.config.instrument_id, reduce_only=True); self.unsubscribe_bars(self.config.bar_type)
