"""Completed-bar market-structure breakouts with ATR and EMA confirmation."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "market-structure-atr-breakout"


def breakout_direction(*, close: float, prior_high: float, prior_low: float, ema: float, atr: float, atr_breakout_multiple: float, allow_long: bool, allow_short: bool) -> str | None:
    """Return a trend-aligned structural breakout."""
    if allow_long and close > prior_high + atr_breakout_multiple * atr and close > ema:
        return "LONG"
    if allow_short and close < prior_low - atr_breakout_multiple * atr and close < ema:
        return "SHORT"
    return None


class MarketStructureAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    structure_period: PositiveInt = 50
    ema_period: PositiveInt = 200
    atr_period: PositiveInt = 14
    atr_breakout_multiple: PositiveFloat = 0.2
    max_hold_bars: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 5.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MarketStructureAtr(Strategy):
    """EMA200-regime market-structure breakout strategy.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, and only when flat with no pending orders. Existing exits
    (EMA regime break, opposite breakout, ``max_hold_bars``) close reduce-only without
    reversing. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending. A position without
    a strategy position record (e.g. after a restart) is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: MarketStructureAtrConfig) -> None:
        super().__init__(config)
        if min(config.structure_period, config.ema_period, config.atr_period) < 4:
            raise ValueError("all indicator periods must be at least 4")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self.bars: deque[Bar] = deque(maxlen=config.structure_period)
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
        ready = len(self.bars) == self.config.structure_period and self.ema.initialized and self.atr.initialized
        prior_high = max((x.high.as_double() for x in self.bars), default=0.0)
        prior_low = min((x.low.as_double() for x in self.bars), default=0.0)
        self._update(bar)
        long = self.portfolio.is_net_long(self.config.instrument_id)
        short = self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = (long or short) and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(long or short):
                return
            long = short = False
        if not ready or self._pending():
            return
        close = bar.close.as_double()
        direction = breakout_direction(close=close, prior_high=prior_high, prior_low=prior_low, ema=self.ema.value, atr=self.atr.value, atr_breakout_multiple=float(self.config.atr_breakout_multiple), allow_long=self.config.allow_long, allow_short=self.config.allow_short)
        if long or short:
            self.hold_bars += 1
            if self.hold_bars >= self.config.max_hold_bars or (long and close < self.ema.value) or (short and close > self.ema.value) or (long and direction == "SHORT") or (short and direction == "LONG"):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if direction:
            self._enter(OrderSide.BUY if direction == "LONG" else OrderSide.SELL, close)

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

    def _update(self, bar: Bar) -> None:
        self.bars.append(bar)
        self.ema.update_raw(bar.close.as_double())
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())

    def _pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.hold_bars = 0
        self.submit_order(self.order_factory.market(self.config.instrument_id, side, quantity))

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

    def on_reset(self) -> None:
        self.bars.clear()
        self.ema.reset()
        self.atr.reset()
        self.hold_bars = 0
        self._exit_pending = False
