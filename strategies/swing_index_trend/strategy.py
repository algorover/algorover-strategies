"""Normalized cumulative swing index with EMA trend and ATR risk control."""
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

STRATEGY_SLUG = "swing-index-trend"


def swing_direction(*, previous: float, current: float, previous_signal: float, signal: float, close: float, ema: float) -> str | None:
    """Return direction only when the swing line crosses and agrees with EMA."""
    if previous <= previous_signal and current > signal and close > ema:
        return "LONG"
    if previous >= previous_signal and current < signal and close < ema:
        return "SHORT"
    return None

class SwingIndexTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_period: PositiveInt = 34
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

class SwingIndexTrend(Strategy):
    """Trade normalized cumulative swing-index crosses in the EMA200 regime.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot and only while flat with no pending orders. The ATR stop is
    fixed from the signal close at entry; a stop breach cancels open orders and latches
    reduce-only closing until flat with nothing pending. A position without a recorded
    stop (restart) is closed through the same latch because the entry ATR distance is
    unknown. Opposite signals and the maximum hold close reduce-only without reversing.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop exit latch and
    restart protection.
    """
    def __init__(self, config: SwingIndexTrendConfig) -> None:
        super().__init__(config)
        if min(config.signal_period, config.ema_period, config.atr_period) < 4:
            raise ValueError("all indicator periods must be at least 4")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_multiple < 0.1:
            raise ValueError("atr_stop_multiple must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = ExponentialMovingAverage(config.signal_period)
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self.index = 0.0
        self.previous_index: float | None = None
        self.previous_signal: float | None = None
        self.previous_close: float | None = None
        self.stop_price = 0.0
        self.hold_bars = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        long = self.portfolio.is_net_long(trade_id)
        short = self.portfolio.is_net_short(trade_id)
        in_position = long or short
        if self._exit_pending or (in_position and self.stop_price <= 0.0):
            # Latched stop exit, or a position without a recorded stop (restart).
            if self._latch_exit(in_position):
                return
            long = short = in_position = False
        if signals is None or self._pending():
            return
        direction = signals
        close = bar.close.as_double()
        if in_position:
            self.hold_bars += 1
            stop_hit = (long and bar.low.as_double() <= self.stop_price) or (short and bar.high.as_double() >= self.stop_price)
            if stop_hit:
                self._latch_exit(True)
                self.stop_price = 0.0
                self.hold_bars = 0
                return
            reverse = (long and direction == "SHORT") or (short and direction == "LONG")
            if reverse or self.hold_bars >= self.config.max_hold_bars:
                self.close_all_positions(trade_id, reduce_only=True)
                self.stop_price = 0.0
                self.hold_bars = 0
            return
        if direction == "LONG":
            self._enter(OrderSide.BUY, close)
        elif direction == "SHORT":
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None | bool:
        """Update indicators; return None before warm-up, else the direction or False."""
        ready = self.previous_index is not None and self.previous_signal is not None and self.signal.initialized and self.ema.initialized and self.atr.initialized
        current, current_signal = self._update(bar)
        if not ready:
            self.previous_index, self.previous_signal = current, current_signal
            return None
        direction = swing_direction(previous=self.previous_index, current=current, previous_signal=self.previous_signal, signal=current_signal, close=bar.close.as_double(), ema=self.ema.value)
        self.previous_index, self.previous_signal = current, current_signal
        return direction or False

    def _update(self, bar: Bar) -> tuple[float, float]:
        close, open_ = bar.close.as_double(), bar.open.as_double()
        high, low = bar.high.as_double(), bar.low.as_double()
        if self.previous_close is not None:
            self.index += ((close - self.previous_close) + 0.5 * (close - open_)) / max(high - low, 0.01)
        self.previous_close = close
        self.signal.update_raw(self.index)
        self.ema.update_raw(close)
        self.atr.update_raw(high, low, close)
        return self.index, self.signal.value

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        distance = self.atr.value * self.config.atr_stop_multiple
        self.stop_price = close - distance if side == OrderSide.BUY else close + distance
        self.hold_bars = 0
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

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

    def _pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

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
        self.unsubscribe_bars(self.config.bar_type)
