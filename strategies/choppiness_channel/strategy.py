"""Trend-aligned Donchian breakouts filtered by the Choppiness Index."""

from __future__ import annotations

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from datetime import timedelta
from math import log10

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def breakout_direction(*, close: float, prior_high: float, prior_low: float, ema: float, choppiness: float, maximum_choppiness: float, allow_long: bool, allow_short: bool) -> str | None:
    """Return a breakout only when the preceding market regime is directional."""
    if choppiness > maximum_choppiness:
        return None
    if allow_long and close > prior_high and close > ema:
        return "LONG"
    if allow_short and close < prior_low and close < ema:
        return "SHORT"
    return None


class ChoppinessChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.30
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0

    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 55
    choppiness_period: PositiveInt = 14
    ema_period: PositiveInt = 100
    atr_period: PositiveInt = 14
    maximum_choppiness: PositiveFloat = 45.0
    atr_stop_multiple: PositiveFloat = 2.0
    max_hold_bars: PositiveInt = 120
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 10


class ChoppinessChannel(Strategy):
    """55-bar breakout strategy gated by a 14-bar Choppiness Index."""
    def __init__(self, config: ChoppinessChannelConfig) -> None:
        super().__init__(config)
        if min(config.channel_period, config.choppiness_period, config.ema_period, config.atr_period) < 4:
            raise ValueError("all indicator periods must be at least 4")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self.bars: deque[Bar] = deque(maxlen=max(config.channel_period, config.choppiness_period + 1))
        self._entry = 0.0
        self._stop_price = 0.0
        self._hold_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop(); return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        ready = len(self.bars) >= max(self.config.channel_period, self.config.choppiness_period + 1) and self.ema.initialized and self.atr.initialized
        prior = list(self.bars)[-self.config.channel_period:]
        high = max((item.high.as_double() for item in prior), default=0.0)
        low = min((item.low.as_double() for item in prior), default=0.0)
        chop = self._choppiness()
        self._update(bar)
        if not ready or self._pending():
            return
        close = bar.close.as_double()
        direction = breakout_direction(close=close, prior_high=high, prior_low=low, ema=self.ema.value, choppiness=chop, maximum_choppiness=float(self.config.maximum_choppiness), allow_long=self.config.allow_long, allow_short=self.config.allow_short)
        long = self.portfolio.is_net_long(self.config.instrument_id)
        short = self.portfolio.is_net_short(self.config.instrument_id)
        if long or short:
            self._hold_bars += 1
            hit_stop = (long and close <= self._stop_price) or (short and close >= self._stop_price)
            exit_trend = (long and close < self.ema.value) or (short and close > self.ema.value)
            if hit_stop or exit_trend or self._hold_bars >= self.config.max_hold_bars:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry = self._stop_price = 0.0; self._hold_bars = 0
            return
        if direction:
            self._enter(OrderSide.BUY if direction == "LONG" else OrderSide.SELL, close)

    def _update(self, bar: Bar) -> None:
        self.ema.update_raw(bar.close.as_double())
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())
        self.bars.append(bar)

    def _choppiness(self) -> float:
        window = list(self.bars)[-self.config.choppiness_period - 1:]
        if len(window) < self.config.choppiness_period + 1:
            return 100.0
        ranges = [max(item.high.as_double() - item.low.as_double(), abs(item.high.as_double() - previous.close.as_double()), abs(item.low.as_double() - previous.close.as_double())) for previous, item in zip(window, window[1:])]
        high = max(item.high.as_double() for item in window[1:]); low = min(item.low.as_double() for item in window[1:])
        return 100.0 * log10(sum(ranges) / max(high - low, 1e-12)) / log10(float(self.config.choppiness_period))

    def _enter(self, side: OrderSide, close: float) -> None:
        if self.instrument is None:
            return
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(self.config.instrument_id, side, quantity)
        self.submit_order(order)
        self._entry = close
        self._stop_price = close - self.atr.value * float(self.config.atr_stop_multiple) if side == OrderSide.BUY else close + self.atr.value * float(self.config.atr_stop_multiple)
        self._hold_bars = 0

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_slug="choppiness-channel-breakout", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="choppiness-channel-breakout", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        """Leave no open orders or positions when the backtest ends."""
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        """Restore indicator and position-tracking state for a fresh run."""
        self.ema.reset(); self.atr.reset(); self.bars.clear()
        self._entry = self._stop_price = 0.0; self._hold_bars = 0

    def _pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id))
