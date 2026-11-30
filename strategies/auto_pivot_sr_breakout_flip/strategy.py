from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt, PositiveFloat
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _ClosePivotTracker:
    """Pine ``ta.pivothigh/pivotlow`` on close with sticky ``valuewhen`` levels."""

    def __init__(self, left: int, right: int) -> None:
        self.left = left
        self.right = right
        self._window = left + right + 1
        self._closes: deque[float] = deque(maxlen=self._window)
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self.resistance: float | None = None
        self.support: float | None = None

    def update(self, close: float, high: float, low: float) -> None:
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._closes) < self._window:
            return
        closes = list(self._closes)
        center = self.left
        window = closes[:center] + closes[center + 1 :]
        if closes[center] > max(window):
            self.resistance = self._highs[center]
        if closes[center] < min(window):
            self.support = self._lows[center]

    def reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self.resistance = None
        self.support = None


class AutoPivotSrBreakoutFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    left_bars: PositiveInt = 50
    right_bars: PositiveInt = 25
    quick_right_bars: PositiveInt = 5
    warmup_days: PositiveInt = 120


class AutoPivotSrBreakoutFlip(Strategy):
    """Quick pivot support/resistance crossover breakout flip.

    FMZ index 5205 (Auto-S-R-Breakout-Strategy.md). Confirmed close pivots with
    ``quickRightBars`` set resistance from pivot high and support from pivot low;
    long on ``crossover(close, support)``, short on ``crossunder(close,
    resistance)``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-20 review: strict ``pivothigh/pivotlow`` on close; same-bar
    long+short signals prefer short like Pine.
    """

    def __init__(self, config: AutoPivotSrBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._quick = _ClosePivotTracker(int(config.left_bars), int(config.quick_right_bars))
        self._prev_close: float | None = None
        self._prev_support: float | None = None
        self._prev_resistance: float | None = None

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
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if not long_sig and not short_sig:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        # Pine evaluates long then short; when both fire, short wins.
        if short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)
        elif long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_support = self._prev_support
        prev_resistance = self._prev_resistance
        self._quick.update(close, high, low)
        support = self._quick.support
        resistance = self._quick.resistance
        long_sig = short_sig = False
        if trade and prev_close is not None:
            if support is not None and prev_support is not None:
                long_sig = _crossed_over(prev_close, prev_support, close, support)
            if resistance is not None and prev_resistance is not None:
                short_sig = _crossed_under(prev_close, prev_resistance, close, resistance)
        self._prev_close = close
        self._prev_support = support
        self._prev_resistance = resistance
        if not trade:
            return None
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=self.config.max_equivalent_leverage,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="auto-pivot-sr-breakout-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="auto-pivot-sr-breakout-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._quick.reset()
        self._prev_close = None
        self._prev_support = None
        self._prev_resistance = None
