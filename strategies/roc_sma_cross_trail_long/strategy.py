from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _pine_rising(values: deque[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    series = list(values)[-(length + 1) :]
    for i in range(length):
        if series[i + 1] <= series[i]:
            return False
    return True


def _pine_falling(values: deque[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    series = list(values)[-(length + 1) :]
    for i in range(length):
        if series[i + 1] >= series[i]:
            return False
    return True


STRATEGY_SLUG = "roc-sma-cross-trail-long"


class RocSmaCrossTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_fast: PositiveInt = 14
    sma_slow: PositiveInt = 100
    sma_ref: PositiveInt = 30
    roc_low: PositiveFloat = 0.023
    roc_high: PositiveFloat = 0.047
    lookback_candles: PositiveInt = 12
    trail_stop_pct: PositiveFloat = 3.62
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RocSmaCrossTrailLong(Strategy):
    """ROC band entry with SMA crossover bias and trailing stop exit.

    FMZ index 3188 (Rate-of-Change-Trading-Strategy.md). Long when low < ref SMA,
    ROC > low threshold, fast SMA rising and slow SMA falling. Pine ratchets
    ``longStopPrice`` while long but only calls ``strategy.exit`` once
    ``enterShort`` is true; exit fills on trailing stop, not an immediate close.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``order_fraction`` (managed
    sizing) replaces the 96% equity stake. Changelog 2026-08-13: arm trailing stop only after
    ``enterShort`` conditions; remove same-bar market exit on signal.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, added
    percent stop from the actual average entry with an exit latch, reduce-only exits.
    """

    def __init__(self, config: RocSmaCrossTrailLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._sma_fast = SimpleMovingAverage(config.sma_fast)
        self._sma_slow = SimpleMovingAverage(config.sma_slow)
        self._sma_ref = SimpleMovingAverage(config.sma_ref)
        self._closes: deque[float] = deque(maxlen=int(config.lookback_candles) + 5)
        self._fast_history: deque[float] = deque(maxlen=3)
        self._slow_history: deque[float] = deque(maxlen=3)
        self._trail_stop: float = 0.0
        self._trail_armed: bool = False
        self._entry_price: float | None = None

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
        signals = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            self._trail_armed = False
            self._trail_stop = 0.0
            self._entry_price = None
            return
        if signals is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long:
            trail_pct = float(self.config.trail_stop_pct) * 0.01
            stop_value = close * (1.0 - trail_pct)
            if self._trail_stop <= 0.0:
                self._trail_stop = stop_value
            else:
                self._trail_stop = max(stop_value, self._trail_stop)
            if signals["exit_armed"]:
                self._trail_armed = True
            if self._trail_armed and self._trail_stop > 0.0 and close <= self._trail_stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._trail_armed = False
                self._trail_stop = 0.0
                self._entry_price = None
                is_long = False

        if signals["enter"] and not is_long and not self._has_pending():
            self._enter(close)
            self._entry_price = close
            self._trail_armed = False
            self._trail_stop = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        self._sma_ref.update_raw(close)
        if not (
            self._sma_fast.initialized
            and self._sma_slow.initialized
            and self._sma_ref.initialized
            and len(self._closes) > int(self.config.lookback_candles)
        ):
            return None

        fast = float(self._sma_fast.value)
        slow = float(self._sma_slow.value)
        ref = float(self._sma_ref.value)
        self._fast_history.append(fast)
        self._slow_history.append(slow)

        lookback = int(self.config.lookback_candles)
        closes = list(self._closes)
        anchor = closes[-lookback - 1]
        roc = (max(anchor, close) - min(anchor, close)) / max(anchor, close)

        enter = (
            low < ref
            and roc > float(self.config.roc_low)
            and _pine_rising(self._fast_history, 1)
            and _pine_falling(self._slow_history, 1)
        )

        open_profit = False
        if trade and self._entry_price is not None:
            open_profit = close > self._entry_price

        exit_armed = (
            close > ref
            and roc > float(self.config.roc_high)
            and _pine_rising(self._closes, 3)
            and open_profit
            and fast > slow
        )

        if not trade:
            return None
        return {"enter": enter, "exit_armed": exit_armed}

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._sma_ref.reset()
        self._closes.clear()
        self._fast_history.clear()
        self._slow_history.clear()
        self._trail_stop = 0.0
        self._trail_armed = False
        self._entry_price = None
