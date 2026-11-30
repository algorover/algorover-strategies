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
from nautilus_trader.indicators import AverageTrueRange, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fractal-atr-grid-limit-bracket"


def pivot_high(highs: deque[float], left: int, right: int) -> float | None:
    if len(highs) < left + right + 1:
        return None
    center = highs[-(right + 1)]
    window = list(highs)[-(left + right + 1) :]
    if center == max(window) and window.count(center) == 1:
        return center
    return None


def pivot_low(lows: deque[float], left: int, right: int) -> float | None:
    if len(lows) < left + right + 1:
        return None
    center = lows[-(right + 1)]
    window = list(lows)[-(left + right + 1) :]
    if center == min(window) and window.count(center) == 1:
        return center
    return None


class FractalAtrGridLimitBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    sma_length: PositiveInt = 50
    grid_multiplier_high: PositiveFloat = 2.0
    grid_multiplier_low: PositiveFloat = 0.5
    trail_stop_multiplier: PositiveFloat = 0.5
    volatility_threshold: PositiveFloat = 1.0
    pivot_left: PositiveInt = 2
    pivot_right: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FractalAtrGridLimitBracket(Strategy):
    """Fractal pivot grid limit entries with ATR brackets.

    FMZ index 5221 (Adaptive-Fractal-Grid-Scalping-Strategy-with-Volatility-Threshold-Optimization-System.md).
    Pine limit buy at ``fractalLow - ATR*gridLow`` when bullish and ATR above threshold;
    limit sell symmetric on fractal high. Brackets refreshed each bar from grid levels.
    Limit fills approximated when bar low/high touches grid price. Source ``period: 1d``.
    2026-08-20 review: keep last valid bracket when pivot is na (Pine exit uses na, not 0).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one position at a time. The fractal brackets are re-anchored
    to new pivots, so an added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar's low/high breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending. A position without a strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch.
    """

    def __init__(self, config: FractalAtrGridLimitBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        span = int(config.pivot_left) + int(config.pivot_right) + 1
        self._highs: deque[float] = deque(maxlen=span + 5)
        self._lows: deque[float] = deque(maxlen=span + 5)
        self._atr = AverageTrueRange(int(config.atr_length))
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._tp_price: float | None = None
        self._sl_price: float | None = None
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
        state = self._advance(bar, trade=True)

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        if is_long:
            self._refresh_long_brackets(state)
            if self._long_bracket_hit(close):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            return
        if is_short:
            self._refresh_short_brackets(state)
            if self._short_bracket_hit(close):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            return

        if self._has_pending():
            return

        if state["atr"] <= float(self.config.volatility_threshold):
            return

        if state["bullish"] and state["fractal_low"] is not None:
            grid_low = state["grid_low"]
            if low <= grid_low:
                self._enter(OrderSide.BUY, close)
                self._refresh_long_brackets(state)
        elif state["bearish"] and state["fractal_high"] is not None:
            grid_high = state["grid_high"]
            if high >= grid_high:
                self._enter(OrderSide.SELL, close)
                self._refresh_short_brackets(state)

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
        self._clear_brackets()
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._atr.update_raw(high, low, close)
        self._sma.update_raw(close)
        if not (self._atr.initialized and self._sma.initialized):
            return None

        left = int(self.config.pivot_left)
        right = int(self.config.pivot_right)
        fractal_high = pivot_high(self._highs, left, right)
        fractal_low = pivot_low(self._lows, left, right)
        atr = float(self._atr.value)
        bullish = close > float(self._sma.value)
        bearish = close < float(self._sma.value)

        grid_high: float | None = None
        grid_low: float | None = None
        long_stop: float | None = None
        short_stop: float | None = None
        if fractal_high is not None:
            grid_high = fractal_high + atr * float(self.config.grid_multiplier_high)
            short_stop = fractal_high + atr * float(self.config.trail_stop_multiplier)
        if fractal_low is not None:
            grid_low = fractal_low - atr * float(self.config.grid_multiplier_low)
            long_stop = fractal_low - atr * float(self.config.trail_stop_multiplier)

        if not trade:
            return None
        return {
            "atr": atr,
            "bullish": bullish,
            "bearish": bearish,
            "fractal_high": fractal_high,
            "fractal_low": fractal_low,
            "grid_high": grid_high,
            "grid_low": grid_low,
            "long_stop": long_stop,
            "short_stop": short_stop,
        }

    def _refresh_long_brackets(self, state: dict[str, float | bool | None]) -> None:
        if state["fractal_high"] is not None and state["grid_high"] is not None:
            self._tp_price = float(state["grid_high"])
        if state["fractal_low"] is not None and state["long_stop"] is not None:
            self._sl_price = float(state["long_stop"])

    def _refresh_short_brackets(self, state: dict[str, float | bool | None]) -> None:
        if state["fractal_low"] is not None and state["grid_low"] is not None:
            self._tp_price = float(state["grid_low"])
        if state["fractal_high"] is not None and state["short_stop"] is not None:
            self._sl_price = float(state["short_stop"])

    def _long_bracket_hit(self, close: float) -> bool:
        if self._tp_price is not None and close >= self._tp_price:
            return True
        return self._sl_price is not None and close <= self._sl_price

    def _short_bracket_hit(self, close: float) -> bool:
        if self._tp_price is not None and close <= self._tp_price:
            return True
        return self._sl_price is not None and close >= self._sl_price

    def _clear_brackets(self) -> None:
        self._tp_price = None
        self._sl_price = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._sma.reset()
        self._clear_brackets()
