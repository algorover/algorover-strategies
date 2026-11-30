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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


def _hull_diff(closes: deque[float], period: int) -> float | None:
    half = max(1, round(period / 2))
    n2ma = _wma(closes, half)
    nma = _wma(closes, period)
    if n2ma is None or nma is None:
        return None
    return 2.0 * n2ma - nma


STRATEGY_SLUG = "double-hull-vwma-macd-tsi-flip"


class DoubleHullVwmaMacdTsiFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_fast: PositiveInt = 7
    hull_slow: PositiveInt = 14
    vwma_period: PositiveInt = 1
    macd_fast: PositiveInt = 7
    macd_slow: PositiveInt = 14
    macd_signal: PositiveInt = 3
    tsi_long: PositiveInt = 5
    tsi_short: PositiveInt = 3
    tsi_signal: PositiveInt = 2
    tsi_upper: float = 4.0
    tsi_lower: float = -4.0
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DoubleHullVwmaMacdTsiFlip(Strategy):
    """Double Hull turtle cross with VWMA, MACD and TSI confirmation.

    FMZ index 4177 — 多重交叉海龟与加权移动平均线与MACD与TSI组合策略Multiple-Crossovers-Turtle-and-Weighted-Moving-Average-and-MACD-and-TSI-Combination-Strategy.md.
    Pine MultiCross: dual Hull diff pairs (7/14) use ``2*wma(half)-wma(full)``,
    VWMA(1)=close filter, MACD 7/14/3, and TSI with EMA signal. Closes precede
    entries on the same bar.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (``order_fraction`` replaces the old balance-based
    ``notional_fraction``). An opposite signal, or a same-bar entry after a close
    condition, closes reduce-only first and defers the new side until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DoubleHullVwmaMacdTsiFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(config.hull_slow, config.macd_slow) * 4 + 10
        self._closes: deque[float] = deque(maxlen=history)
        self._diff_fast: deque[float] = deque(maxlen=history)
        self._diff1_fast: deque[float] = deque(maxlen=history)
        self._diff_slow: deque[float] = deque(maxlen=history)
        self._diff1_slow: deque[float] = deque(maxlen=history)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._tsi_pc1 = ExponentialMovingAverage(int(config.tsi_long))
        self._tsi_pc2 = ExponentialMovingAverage(int(config.tsi_short))
        self._tsi_abs1 = ExponentialMovingAverage(int(config.tsi_long))
        self._tsi_abs2 = ExponentialMovingAverage(int(config.tsi_short))
        self._tsi_signal = ExponentialMovingAverage(int(config.tsi_signal))
        self._prev_price: float | None = None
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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._risk_guard(bar.high.as_double(), bar.low.as_double()):
            return
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and state["close_long"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if is_short and state["close_short"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if state["long"] and self.config.allow_long and not is_long:
            self._open_when_flat(OrderSide.BUY, close)
        elif state["short"] and self.config.allow_short and not is_short:
            self._open_when_flat(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)

        keh = int(self.config.hull_fast)
        teh = int(self.config.hull_slow)
        sqrt_k = max(1, round(math.sqrt(keh)))
        sqrt_t = max(1, round(math.sqrt(teh)))

        if len(self._closes) < max(teh, keh) + 3:
            return None

        diff = _hull_diff(self._closes, keh)
        if diff is None:
            return None
        self._diff_fast.append(diff)

        lag2 = deque(list(self._closes)[:-2], maxlen=len(self._closes))
        diff1 = _hull_diff(lag2, keh)
        if diff1 is None:
            return None
        self._diff1_fast.append(diff1)

        diff2 = _hull_diff(self._closes, teh)
        if diff2 is None:
            return None
        self._diff_slow.append(diff2)

        diff3 = _hull_diff(lag2, teh)
        if diff3 is None:
            return None
        self._diff1_slow.append(diff3)

        n1 = _wma(self._diff_fast, sqrt_k)
        n2 = _wma(self._diff1_fast, sqrt_k)
        n3 = _wma(self._diff_slow, sqrt_t)
        n4 = _wma(self._diff1_slow, sqrt_t)
        if n1 is None or n2 is None or n3 is None or n4 is None:
            return None

        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            return None
        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None
        a_macd = float(self._macd_signal.value)

        prev_price = self._prev_price
        self._prev_price = close
        if prev_price is None:
            return None
        pc = close - prev_price
        self._tsi_pc1.update_raw(pc)
        if self._tsi_pc1.initialized:
            self._tsi_pc2.update_raw(float(self._tsi_pc1.value))
        self._tsi_abs1.update_raw(abs(pc))
        if self._tsi_abs1.initialized:
            self._tsi_abs2.update_raw(float(self._tsi_abs1.value))
        if not self._tsi_pc2.initialized or not self._tsi_abs2.initialized:
            return None
        denom = float(self._tsi_abs2.value)
        tsi_value = 0.0 if denom == 0.0 else 100.0 * float(self._tsi_pc2.value) / denom
        self._tsi_signal.update_raw(tsi_value)
        if not self._tsi_signal.initialized:
            return None
        tsi_sig = float(self._tsi_signal.value)

        vwma = close
        close_long = n1 < n2 and n3 < n4 and n1 > vwma
        close_short = n1 > n2 and n3 > n4 and n1 < vwma
        long_sig = (
            n1 > n2
            and macd > a_macd
            and n1 < vwma
            and n3 > n4
            and tsi_sig > float(self.config.tsi_lower)
        )
        short_sig = (
            n1 < n2
            and macd < a_macd
            and n1 > vwma
            and n3 < n4
            and tsi_sig < float(self.config.tsi_upper)
        )
        if not trade:
            return None
        return {
            "long": long_sig,
            "short": short_sig,
            "close_long": close_long,
            "close_short": close_short,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _risk_guard(self, high: float, low: float) -> bool:
        """Apply the loss exit and exit latch; True while an exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open_when_flat(self, side: OrderSide, price: float) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, price)
            return
        self._deferred_entry = (side, price)
        if not self._has_pending():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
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
        self._diff_fast.clear()
        self._diff1_fast.clear()
        self._diff_slow.clear()
        self._diff1_slow.clear()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._tsi_pc1.reset()
        self._tsi_pc2.reset()
        self._tsi_abs1.reset()
        self._tsi_abs2.reset()
        self._tsi_signal.reset()
        self._prev_price = None
        self._exit_pending = False
        self._deferred_entry = None
