from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _gaussian_kernel(closes: list[float], reg_length: int, h: float) -> float:
    num = 0.0
    den = 0.0
    for i in range(reg_length):
        if i >= len(closes):
            break
        y = closes[-(i + 1)]
        weight = math.exp(-0.5 * (i / h) ** 2)
        num += y * weight
        den += weight
    return num / den if den > 0.0 else closes[-1]


def _epanechnikov_kernel(closes: list[float], reg_length: int, h: float) -> float:
    num = 0.0
    den = 0.0
    for i in range(reg_length):
        if i >= len(closes):
            break
        y = closes[-(i + 1)]
        ratio = i / h
        weight = (1.0 - ratio ** 2) if abs(ratio) <= 1.0 else 0.0
        num += y * weight
        den += weight
    return num / den if den > 0.0 else closes[-1]


STRATEGY_SLUG = "dr-mkr-rsi-risk-trail-flip"


class DrMkrRsiRiskTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 10
    sma_length: PositiveInt = 10
    atr_multiplier: PositiveFloat = 1.2
    regression_period: PositiveInt = 30
    gaussian_band: PositiveFloat = 5.0
    epanechnikov_band: PositiveFloat = 5.0
    gaussian_weight: PositiveFloat = 0.5
    rsi_period: PositiveInt = 14
    rsi_long_max: PositiveFloat = 70.0
    rsi_short_min: PositiveFloat = 30.0
    trail_risk_fraction: PositiveFloat = 0.8
    tp_close_fraction: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DrMkrRsiRiskTrailFlip(Strategy):
    """Dynamic Reactor + Multi-Kernel Regression with RSI filter and risk trail.

    FMZ index 4112 (多核心回归动态反应器趋势跟踪策略-Multi-Kernel-Regression-Dynamic-Reactor-Trend-Following-Strategy.md).
    Buy on MKR cross above DR with RSI<70; sell on crossunder with RSI>30; 1:1 TP
    on half size and trailing stop at 0.8× risk. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the opposite position is live. The
    added ``stop_loss_pct`` loss exit (the source trail only arms after profit) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DrMkrRsiRiskTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.0 < config.tp_close_fraction <= 1.0:
            raise ValueError("tp_close_fraction must be in (0, 1]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        need = int(config.regression_period) + int(config.sma_length) + 5
        self._closes: deque[float] = deque(maxlen=need)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period))
        self._final_upper: float | None = None
        self._final_lower: float | None = None
        self._trend = 1
        self._prev_mkr: float | None = None
        self._prev_dr: float | None = None
        self._entry_price = 0.0
        self._risk_value = 0.0
        self._tp_price = 0.0
        self._trail_offset = 0.0
        self._trail_points = 0.0
        self._best_price = 0.0
        self._trail_active = False
        self._trail_stop = 0.0
        self._tp1_hit = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(high, low, is_long=is_long):
            self._exit_pending = True

        if not self._exit_pending:
            if is_long:
                self._manage_long(high, low)
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
            elif is_short:
                self._manage_short(high, low)
                is_short = self.portfolio.is_net_short(self.config.instrument_id)

        signals = self._advance(bar, trade=True)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            self._clear_risk()
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals["buy"] and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, close, float(signals["final_lower"]))
                return
            self._open(OrderSide.BUY, close, float(signals["final_lower"]))
        elif signals["sell"] and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, close, float(signals["final_upper"]))
                return
            self._open(OrderSide.SELL, close, float(signals["final_upper"]))

    def _defer_flip(self, side: OrderSide, close: float, band: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close, band)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _open(self, side: OrderSide, close: float, band: float) -> None:
        if not self._enter(side, close):
            return
        if side == OrderSide.BUY:
            self._arm_long_risk(close, band)
        else:
            self._arm_short_risk(close, band)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, band = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._clear_risk()
        self._open(side, price, band)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _arm_long_risk(self, close: float, final_lower: float) -> None:
        self._entry_price = close
        self._risk_value = max(close - final_lower, close * 0.001)
        self._tp_price = close + self._risk_value
        frac = float(self.config.trail_risk_fraction)
        self._trail_offset = self._risk_value * frac
        self._trail_points = self._risk_value * frac
        self._best_price = close
        self._trail_active = False
        self._trail_stop = 0.0
        self._tp1_hit = False

    def _arm_short_risk(self, close: float, final_upper: float) -> None:
        self._entry_price = close
        self._risk_value = max(final_upper - close, close * 0.001)
        self._tp_price = close - self._risk_value
        frac = float(self.config.trail_risk_fraction)
        self._trail_offset = self._risk_value * frac
        self._trail_points = self._risk_value * frac
        self._best_price = close
        self._trail_active = False
        self._trail_stop = 0.0
        self._tp1_hit = False

    def _manage_long(self, high: float, low: float) -> None:
        if self._entry_price <= 0.0:
            return
        if not self._tp1_hit and high >= self._tp_price:
            self._close_fraction(float(self.config.tp_close_fraction))
            self._tp1_hit = True
        self._best_price = max(self._best_price, high)
        if self._best_price - self._entry_price >= self._trail_points:
            self._trail_active = True
        if self._trail_active:
            trail = self._best_price - self._trail_offset
            self._trail_stop = max(self._trail_stop, trail) if self._trail_stop > 0.0 else trail
            if low <= self._trail_stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk()

    def _manage_short(self, high: float, low: float) -> None:
        if self._entry_price <= 0.0:
            return
        if not self._tp1_hit and low <= self._tp_price:
            self._close_fraction(float(self.config.tp_close_fraction))
            self._tp1_hit = True
        self._best_price = min(self._best_price, low)
        if self._entry_price - self._best_price >= self._trail_points:
            self._trail_active = True
        if self._trail_active:
            trail = self._best_price + self._trail_offset
            if self._trail_stop <= 0.0:
                self._trail_stop = trail
            else:
                self._trail_stop = min(self._trail_stop, trail)
            if high >= self._trail_stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk()

    def _close_fraction(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        pos = positions[0]
        qty = abs(float(pos.quantity))
        close_qty = qty * fraction
        if close_qty <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(close_qty, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            )
        )

    def _clear_risk(self) -> None:
        self._entry_price = 0.0
        self._risk_value = 0.0
        self._tp_price = 0.0
        self._trail_offset = 0.0
        self._trail_points = 0.0
        self._best_price = 0.0
        self._trail_active = False
        self._trail_stop = 0.0
        self._tp1_hit = False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._atr.update_raw(high, low, close)
        self._sma.update_raw(close)
        self._rsi.update_raw(close)
        if not self._atr.initialized or not self._sma.initialized or not self._rsi.initialized:
            return None
        if len(self._closes) < int(self.config.regression_period):
            return None

        atr = float(self._atr.value)
        sma = float(self._sma.value)
        mult = float(self.config.atr_multiplier)
        basic_upper = sma + atr * mult
        basic_lower = sma - atr * mult
        prev_close = self._closes[-2] if len(self._closes) >= 2 else close
        if self._final_upper is None:
            self._final_upper = basic_upper
            self._final_lower = basic_lower
        else:
            prev_upper = self._final_upper
            prev_lower = self._final_lower
            if prev_close > prev_upper:
                self._final_upper = max(basic_upper, prev_upper)
            else:
                self._final_upper = basic_upper
            if prev_close < prev_lower:
                self._final_lower = min(basic_lower, prev_lower)
            else:
                self._final_lower = basic_lower

            if close > prev_upper:
                self._trend = 1
            elif close < prev_lower:
                self._trend = -1

        dr_line = self._final_lower if self._trend == 1 else self._final_upper
        closes = list(self._closes)
        reg_len = int(self.config.regression_period)
        h1 = float(self.config.gaussian_band)
        h2 = float(self.config.epanechnikov_band)
        alpha = float(self.config.gaussian_weight)
        reg_gauss = _gaussian_kernel(closes, reg_len, h1)
        reg_epan = _epanechnikov_kernel(closes, reg_len, h2)
        mkr = alpha * reg_gauss + (1.0 - alpha) * reg_epan

        buy = sell = False
        if self._prev_mkr is not None and self._prev_dr is not None:
            rsi = float(self._rsi.value)
            buy = _crossed_over(self._prev_mkr, self._prev_dr, mkr, dr_line) and rsi < float(
                self.config.rsi_long_max
            )
            sell = _crossed_under(self._prev_mkr, self._prev_dr, mkr, dr_line) and rsi > float(
                self.config.rsi_short_min
            )

        self._prev_mkr = mkr
        self._prev_dr = dr_line
        if not trade:
            return None
        return {
            "buy": buy,
            "sell": sell,
            "final_lower": self._final_lower or basic_lower,
            "final_upper": self._final_upper or basic_upper,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )
        return True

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self._sma.reset()
        self._rsi.reset()
        self._final_upper = None
        self._final_lower = None
        self._trend = 1
        self._prev_mkr = None
        self._prev_dr = None
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_risk()
