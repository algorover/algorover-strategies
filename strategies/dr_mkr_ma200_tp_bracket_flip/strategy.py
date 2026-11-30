from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dr-mkr-ma200-tp-bracket-flip"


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


class DrMkrMa200TpBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    sma_length: PositiveInt = 20
    atr_multiplier: PositiveFloat = 1.5
    regression_period: PositiveInt = 50
    gaussian_band: PositiveFloat = 10.0
    epanechnikov_band: PositiveFloat = 10.0
    gaussian_weight: PositiveFloat = 0.5
    ma200_length: PositiveInt = 200
    consolidation_range_pct: PositiveFloat = 1.0
    tp1_pct: PositiveFloat = 1.5
    tp2_pct: PositiveFloat = 3.0
    tp3_pct: PositiveFloat = 4.5
    stop_loss_pct: PositiveFloat = 1.0
    tp1_fraction: PositiveFloat = 0.33
    tp2_fraction: PositiveFloat = 0.33
    tp3_fraction: PositiveFloat = 0.34
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DrMkrMa200TpBracketFlip(Strategy):
    """DR + MKR crossover with MA200 filter and triple percent brackets.

    FMZ index 4113 (多核心回归动态趋势跟踪交易策略-Multi-Kernel-Regression-Dynamic-Trend-Trading-Strategy.md).
    Long when MKR crosses above DR with price above MA200 and outside consolidation band;
    short symmetric below MA200. Triple take-profits at 1.5/3.0/4.5% and 1% stop.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; brackets are armed only when the entry is submitted. Take
    profits are reduce-only market partial closes sized from the current actual strategy
    position and never pass through entry sizing. An opposite signal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed`` proves
    the account flat with no pending orders. The source ``stop_loss_pct`` stop (and a
    position without armed brackets, e.g. after restart) cancels open orders and latches
    reduce-only closes until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip, stop
    exit latch, bracket arming on submitted entries.
    """

    def __init__(self, config: DrMkrMa200TpBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        fractions = (config.tp1_fraction, config.tp2_fraction, config.tp3_fraction)
        if any(f > 1.0 for f in fractions) or sum(fractions) > 1.0 + 1e-9:
            raise ValueError("take-profit fractions must each be <= 1 and sum to <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        need = max(int(config.regression_period), int(config.ma200_length)) + 5
        self._closes: deque[float] = deque(maxlen=need)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._ma200 = SimpleMovingAverage(int(config.ma200_length))
        self._final_upper: float | None = None
        self._final_lower: float | None = None
        self._trend = 1
        self._prev_mkr: float | None = None
        self._prev_dr: float | None = None
        self._entry_price = 0.0
        self._tp_prices: list[float] = []
        self._tp_hit: list[bool] = []
        self._stop_price = 0.0
        self._side = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # Indicators advance on every bar, independent of bracket management.
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = False
        if in_position and not self._exit_pending:
            stop_hit = self._manage_brackets(high, low)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        if signals["buy"] == signals["sell"]:
            return
        side = OrderSide.BUY if signals["buy"] else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _arm_brackets_long(self, entry: float) -> None:
        self._entry_price = entry
        self._side = 1
        tp1 = float(self.config.tp1_pct) / 100.0
        tp2 = float(self.config.tp2_pct) / 100.0
        tp3 = float(self.config.tp3_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._tp_prices = [
            entry * (1.0 + tp1),
            entry * (1.0 + tp2),
            entry * (1.0 + tp3),
        ]
        self._tp_hit = [False, False, False]
        self._stop_price = entry * (1.0 - sl)

    def _arm_brackets_short(self, entry: float) -> None:
        self._entry_price = entry
        self._side = -1
        tp1 = float(self.config.tp1_pct) / 100.0
        tp2 = float(self.config.tp2_pct) / 100.0
        tp3 = float(self.config.tp3_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._tp_prices = [
            entry * (1.0 - tp1),
            entry * (1.0 - tp2),
            entry * (1.0 - tp3),
        ]
        self._tp_hit = [False, False, False]
        self._stop_price = entry * (1.0 + sl)

    def _manage_brackets(self, high: float, low: float) -> bool:
        """Submit reduce-only partial take profits; return True when the stop is breached.

        A position without armed brackets (restart or external fill) also returns True so it
        is closed rather than held unprotected.
        """
        if self._entry_price <= 0.0 or self._side == 0:
            return True
        fractions = [
            float(self.config.tp1_fraction),
            float(self.config.tp2_fraction),
            float(self.config.tp3_fraction),
        ]
        if self._side == 1:
            if low <= self._stop_price:
                return True
            for index, tp in enumerate(self._tp_prices):
                if not self._tp_hit[index] and high >= tp:
                    self._close_fraction(fractions[index])
                    self._tp_hit[index] = True
        else:
            if high >= self._stop_price:
                return True
            for index, tp in enumerate(self._tp_prices):
                if not self._tp_hit[index] and low <= tp:
                    self._close_fraction(fractions[index])
                    self._tp_hit[index] = True
        return False

    def _close_fraction(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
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

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._tp_prices = []
        self._tp_hit = []
        self._stop_price = 0.0
        self._side = 0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._atr.update_raw(high, low, close)
        self._sma.update_raw(close)
        self._ma200.update_raw(close)
        if not self._atr.initialized or not self._sma.initialized or not self._ma200.initialized:
            return None
        if len(self._closes) < int(self.config.regression_period):
            return None

        ma200 = float(self._ma200.value)
        cons = float(self.config.consolidation_range_pct)
        is_consolidation = abs(close - ma200) / ma200 * 100.0 < cons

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
        mkr = alpha * _gaussian_kernel(closes, reg_len, h1) + (1.0 - alpha) * _epanechnikov_kernel(
            closes, reg_len, h2
        )

        buy = sell = False
        if self._prev_mkr is not None and self._prev_dr is not None:
            cross_up = _crossed_over(self._prev_mkr, self._prev_dr, mkr, dr_line)
            cross_dn = _crossed_under(self._prev_mkr, self._prev_dr, mkr, dr_line)
            buy = cross_up and close > ma200 and not is_consolidation
            sell = cross_dn and close < ma200 and not is_consolidation

        self._prev_mkr = mkr
        self._prev_dr = dr_line
        if not trade:
            return None
        return {"buy": buy, "sell": sell}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        if side == OrderSide.BUY:
            self._arm_brackets_long(price)
        else:
            self._arm_brackets_short(price)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._atr.reset()
        self._sma.reset()
        self._ma200.reset()
        self._final_upper = None
        self._final_lower = None
        self._trend = 1
        self._prev_mkr = None
        self._prev_dr = None
        self._clear_brackets()
