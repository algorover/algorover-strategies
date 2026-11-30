from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)

STRATEGY_SLUG = "fisher-stoch-trail-flip"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


def wma_next(values: deque[float], value: float, period: int) -> float | None:
    values.append(value)
    if len(values) < period:
        return None
    weights = range(1, period + 1)
    window = list(values)[-period:]
    return sum(w * v for w, v in zip(weights, window, strict=True)) / sum(weights)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FisherStochTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 19
    smooth_length: PositiveInt = 4
    upper_line: float = 82.05
    lower_line: float = 19.0
    dynamic_start_multiplier: float = 68.3
    trail_activation_pips: PositiveFloat = 245.0
    dynamic_offset_multiplier: float = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class FisherStochTrailFlip(Strategy):
    """Fisher-transform stoch zone cross with dynamic ATR trailing exits.

    FMZ index 3503 (Dynamic-Trailing-Stop-Optimization-Strategy-Based-on-Ichimoku-Cloud.md).
    Title references Ichimoku but executable Pine uses a Fisher-style stoch oscillator
    ``k`` with ``crossover(k, dl)`` / ``crossunder(k, ul)`` entries and dynamic ATR
    trailing ``strategy.exit`` (``udts`` + ``udto`` defaults). Pine ``trail_points`` /
    ``trail_offset`` mintick semantics are approximated with entry-time ATR-derived
    price fractions (``/100`` pip scaling from source). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-14: flip flatten before ``_has_pending()`` gate.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (managed ``order_fraction`` replaces percent-of-equity
    sizing). An opposite cross closes the open position reduce-only first and defers the
    new entry until ``on_position_closed`` proves the account flat with no pending
    orders. The dynamic trail is kept, but with the default parameters its initial
    distance usually exceeds 100% of price, so the added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed bar breaches the percentage from
    the actual average entry price. Trail and stop exits latch (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (notional_fraction 0.3 →
    order_fraction 0.3 at leverage 1), close-then-open flip, stop_loss_pct and exit latch.
    """

    def __init__(self, config: FisherStochTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.trail_activation_pips < 0.01:
            raise ValueError("trail_activation_pips must be at least 0.01")
        if config.dynamic_start_multiplier <= 0.0:
            raise ValueError("dynamic_start_multiplier must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.stoch_length)
        smooth = int(config.smooth_length)
        self._ohlc_window: deque[tuple[float, float, float]] = deque(maxlen=length)
        self._v1_window: deque[float] = deque(maxlen=smooth)
        self._prev_close: float | None = None
        self._atr: float | None = None
        self._atr_seed: list[float] = []
        self._atr_history: deque[float] = deque(maxlen=int(config.stoch_length) + 2)
        self._prev_k: float | None = None
        self._k: float | None = None
        self._v_value = 0.0
        self._trail_stop_price = 0.0
        self._trail_offset_frac = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, dict[str, float]] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        trail_hit = False
        if is_long and self._trail_stop_price > 0.0:
            candidate = close * (1.0 - self._trail_offset_frac)
            self._trail_stop_price = max(self._trail_stop_price, candidate)
            trail_hit = low <= self._trail_stop_price
        elif is_short and self._trail_stop_price > 0.0:
            candidate = close * (1.0 + self._trail_offset_frac)
            self._trail_stop_price = min(self._trail_stop_price, candidate)
            trail_hit = high >= self._trail_stop_price
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)

        state = self._advance(bar)

        if self._exit_pending or trail_hit or stop_hit:
            self._trail_stop_price = 0.0
            self._trail_offset_frac = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if state is None:
            return
        buy = crossed_over(state["prev_k"], self.config.lower_line, state["k"], self.config.lower_line)
        sell = crossed_under(state["prev_k"], self.config.upper_line, state["k"], self.config.upper_line)
        if buy == sell or (buy and is_long) or (sell and is_short) or self._has_pending():
            return
        side = OrderSide.BUY if buy else OrderSide.SELL
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, state)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, state)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, state = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, state)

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
        """Loss exit from the actual average entry; rebuilt from the cache after restart."""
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

    def _advance(self, bar: Bar) -> dict[str, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if self._prev_close is not None:
            true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            period = int(self.config.stoch_length)
            if self._atr is None:
                self._atr_seed.append(true_range)
                if len(self._atr_seed) >= period:
                    self._atr = sum(self._atr_seed) / period
            else:
                self._atr = rma_next(self._atr, true_range, period)
        self._prev_close = close

        stoch = self._stoch(close, high, low)
        if stoch is None or self._atr is None:
            return None

        v1 = 0.1 * (stoch - 50.0)
        v2 = wma_next(self._v1_window, v1, int(self.config.smooth_length))
        if v2 is None:
            return None
        next_value = 0.66 * v2 + 0.67 * self._v_value
        if next_value > 0.99:
            next_value = 0.999
        elif next_value < -0.99:
            next_value = -0.999
        self._v_value = next_value
        prev_k = self._k
        k = (math.exp(2.0 * v2) - 1.0) / (math.exp(2.0 * v2) + 1.0) * 50.0 + 50.0
        self._k = k
        self._atr_history.append(self._atr)
        if prev_k is None:
            return None
        return {"prev_k": prev_k, "k": k, "atr": self._atr}

    def _stoch(self, close: float, high: float, low: float) -> float | None:
        self._ohlc_window.append((close, high, low))
        length = int(self.config.stoch_length)
        if len(self._ohlc_window) < length:
            return None
        window = list(self._ohlc_window)[-length:]
        highest = max(item[1] for item in window)
        lowest = min(item[2] for item in window)
        if highest == lowest:
            return 50.0
        return 100.0 * (close - lowest) / (highest - lowest)

    def _dynamic_trail_fractions(self, atr: float) -> tuple[float, float]:
        atr_values = list(self._atr_history)
        if len(atr_values) < 2:
            return 0.02, 0.005
        gains = sum(1 for i in range(1, len(atr_values)) if atr_values[i] > atr_values[i - 1])
        losses = sum(1 for i in range(1, len(atr_values)) if atr_values[i] < atr_values[i - 1])
        if losses == 0:
            rsi_atr = 100.0
        else:
            rs = gains / losses
            rsi_atr = 100.0 - (100.0 / (1.0 + rs))
        activation = rsi_atr / float(self.config.dynamic_start_multiplier) * float(
            self.config.trail_activation_pips,
        ) / 100.0
        offset = (sum(atr_values[-2:]) / 2.0) * 100.0 * float(
            self.config.dynamic_offset_multiplier,
        ) / max(atr_values[-1], 1.0) / 100.0
        return max(activation, 0.001), max(offset, 0.0005)

    def _enter(self, side: OrderSide, price: float, state: dict[str, float]) -> None:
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
        activation, offset = self._dynamic_trail_fractions(state["atr"])
        self._trail_offset_frac = offset
        if side == OrderSide.BUY:
            self._trail_stop_price = price * (1.0 - activation)
        else:
            self._trail_stop_price = price * (1.0 + activation)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ohlc_window.clear()
        self._v1_window.clear()
        self._prev_close = None
        self._atr = None
        self._atr_seed.clear()
        self._atr_history.clear()
        self._prev_k = None
        self._k = None
        self._v_value = 0.0
        self._trail_stop_price = 0.0
        self._trail_offset_frac = 0.0
        self._exit_pending = False
        self._deferred_entry = None
