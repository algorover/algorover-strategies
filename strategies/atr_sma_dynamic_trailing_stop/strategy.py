from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Deque

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def sma_entry_signal(closes: list[float], period: int) -> bool:
    """Return the source long-entry condition for a completed bar."""
    if len(closes) < period:
        return False
    return closes[-1] > sum(closes[-period:]) / period


def next_long_trailing_stop(
    *,
    close: float,
    trailing_percent: float,
    previous_stop: float | None,
) -> float:
    """Return the monotonic close-based stop used for an open long position."""
    stop_value = close * (1.0 - trailing_percent)
    return stop_value if previous_stop is None else max(stop_value, previous_stop)


def next_atr_visual_stop(
    *,
    close: float,
    previous_close: float | None,
    previous_stop: float | None,
    loss: float,
) -> float:
    """Return the recursive ATR plot value without using it for trade decisions."""
    prior_stop = 0.0 if previous_stop is None else previous_stop
    if previous_close is None:
        return close - loss if close > prior_stop else close + loss
    if close > prior_stop and previous_close > prior_stop:
        return max(prior_stop, close - loss)
    if close < prior_stop and previous_close < prior_stop:
        return min(prior_stop, close + loss)
    return close - loss if close > prior_stop else close + loss


class AtrSmaDynamicTrailingStopConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the executable behavior of FMZ strategy 444361."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 50
    trailing_percent: PositiveFloat = 0.20
    key_value: PositiveFloat = 3.0
    atr_period: PositiveInt = 10
    warmup_days: PositiveInt = 60


class AtrSmaDynamicTrailingStop(Strategy):
    """Enter long above SMA(50) and maintain a 20 percent trailing stop."""

    def __init__(self, config: AtrSmaDynamicTrailingStopConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period)
        self._closes: Deque[float] = deque(maxlen=int(config.sma_period))
        self._previous_close: float | None = None
        self._atr_visual_stop: float | None = None
        self._long_stop: float | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        should_enter = self._update_indicators(bar)
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            self._long_stop = None
            if should_enter and not self._has_pending_orders():
                self._enter_long()
            return

        position = positions[0]
        if not position.is_long:
            return

        next_stop = next_long_trailing_stop(
            close=bar.close.as_double(),
            trailing_percent=float(self.config.trailing_percent),
            previous_stop=self._long_stop,
        )
        if self._long_stop is None or next_stop > self._long_stop:
            self._replace_long_stop(position.quantity.as_double(), next_stop)
        self._long_stop = next_stop

    def _update_indicators(self, bar: Bar) -> bool:
        """Update the source calculations and return the SMA entry condition."""
        close = bar.close.as_double()
        self._closes.append(close)
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        if self.atr.initialized:
            self._atr_visual_stop = next_atr_visual_stop(
                close=close,
                previous_close=self._previous_close,
                previous_stop=self._atr_visual_stop,
                loss=float(self.config.key_value) * self.atr.value,
            )
        self._previous_close = close
        return sma_entry_signal(list(self._closes), int(self.config.sma_period))

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self) -> None:
        assert self.instrument is not None
        try:
            price = self._closes[-1]
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, order_fraction=float(self.config.order_fraction), leverage=float(self.config.leverage), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price)
            quantity = self.instrument.make_qty(decision.target_notional / price, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

    def _replace_long_stop(self, quantity_value: float, stop_price: float) -> None:
        assert self.instrument is not None
        self.cancel_all_orders(self.config.instrument_id)
        try:
            quantity = self.instrument.make_qty(quantity_value, round_down=True)
            trigger_price = self.instrument.make_price(stop_price)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                trigger_price=trigger_price,
                reduce_only=True,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._closes.clear()
        self._previous_close = None
        self._atr_visual_stop = None
        self._long_stop = None
