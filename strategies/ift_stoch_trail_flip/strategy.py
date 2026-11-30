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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _wma_next(values: deque[float], value: float, period: int) -> float | None:
    values.append(value)
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(w * v for w, v in zip(weights, window, strict=True)) / sum(weights)


STRATEGY_SLUG = "ift-stoch-trail-flip"


def stop_breached(side: int, average_entry: float | None, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill, compared scaled by 100.

    An open position without a known average entry fails closed.
    """
    if side == 0:
        return False
    if average_entry is None or average_entry <= 0.0:
        return True
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)


class IftStochTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 19
    smooth_length: PositiveInt = 4
    upper_line: float = 0.64
    lower_line: float = -0.62
    use_trailing_stop: bool = True
    trail_activation_pips: PositiveFloat = 245.0
    trail_offset_pips: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class IftStochTrailFlip(Strategy):
    """Inverse Fisher transform stoch cross with trailing stop exits.

    FMZ index 5625 (Random-Fisher-Transform-Temporary-Stop-Reverse-STOCH-Indicator-Quantitative-Strategy.md).
    ``INVLine = fisher(wma(0.1*(stoch-50)))`` on [-1,1]; long on ``crossover(INVLine, dl)``,
    short on ``crossunder(INVLine, ul)``;     ``strategy.exit`` trail mapped from Pine ``trail_points`` / ``trail_offset`` tick distances.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-21: initial port.
    Changelog 2026-08-21: review — trail activation/offset use mintick multiples, not /100 fractions.

    Managed runtime (Strategy Refactor V3): each opening order targets
    ``initial_capital * leverage * order_fraction`` through the shared
    ``capital_fraction_decision`` with the Runtime exposure snapshot. A
    ``stop_loss_pct`` stop from the actual average fill and the trailing stop
    latch a reduce-only exit until flat with nothing pending; an open position
    without trail state (restart) rebuilds it from the actual average fill.
    Opposite crosses close reduce-only first and open once flat.
    """

    def __init__(self, config: IftStochTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.stoch_length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self._v1_window: deque[float] = deque(maxlen=int(config.smooth_length))
        self._prev_inv: float | None = None
        self._inv: float | None = None
        self._vol_stop_price = 0.0
        self._trail_activation_dist = 0.0
        self._trail_offset_dist = 0.0
        self._entry_price = 0.0
        self._best_price = 0.0
        self._trail_active = False
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
        self._last_close = close
        state = self._advance(bar)
        side = self._current_side()
        average = self._average_entry()

        trail_hit = False
        if self.config.use_trailing_stop and side != 0:
            if self._trail_offset_dist <= 0.0 and average is not None and average > 0.0:
                # Restart or unrecorded position: rebuild the trail from the actual fill.
                self._init_trail(side, average)
            trail_hit = self._update_trail(side, high=high, low=low)
        if self._exit_pending or trail_hit or stop_breached(
            side, average, high, low, float(self.config.stop_loss_pct),
        ):
            self._latch_risk_exit(side)
            if self._exit_pending:
                return
            side = 0
        if side != 0:
            self._pending_reversal = 0
        if state is None:
            return

        buy = _crossed_over(
            state["prev_inv"],
            self.config.lower_line,
            state["inv"],
            self.config.lower_line,
        )
        sell = _crossed_under(
            state["prev_inv"],
            self.config.upper_line,
            state["inv"],
            self.config.upper_line,
        )
        if not buy and not sell:
            return
        if self._has_pending():
            return
        target = 1 if buy and side != 1 else -1 if sell and side != -1 else 0
        if target == 0:
            return
        if side != 0:
            # Close-then-open reversal: the new side is sized only once flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, close)

    def _update_trail(self, side: int, *, high: float, low: float) -> bool:
        """Advance the source trailing stop; return whether the bar crossed it."""
        if self._trail_offset_dist <= 0.0:
            return False
        if side == 1:
            self._best_price = max(self._best_price, high)
            if (
                not self._trail_active
                and self._best_price - self._entry_price >= self._trail_activation_dist
            ):
                self._trail_active = True
            if self._trail_active:
                self._vol_stop_price = max(
                    self._vol_stop_price,
                    self._best_price - self._trail_offset_dist,
                )
            return self._vol_stop_price > 0.0 and low <= self._vol_stop_price
        self._best_price = min(self._best_price, low) if self._best_price > 0.0 else low
        if (
            not self._trail_active
            and self._entry_price - self._best_price >= self._trail_activation_dist
        ):
            self._trail_active = True
        if self._trail_active:
            self._vol_stop_price = min(
                self._vol_stop_price,
                self._best_price + self._trail_offset_dist,
            )
        return self._vol_stop_price > 0.0 and high >= self._vol_stop_price

    def _init_trail(self, side: int, price: float) -> None:
        activation, offset = self._trail_distances()
        self._trail_activation_dist = activation
        self._trail_offset_dist = offset
        self._entry_price = price
        self._best_price = price
        self._trail_active = False
        self._vol_stop_price = price - offset if side == 1 else price + offset

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False
            self._clear_trail()

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._clear_trail()
        self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _advance(self, bar: Bar) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        length = int(self.config.stoch_length)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._closes) < length:
            return None
        hh = max(self._highs)
        ll = min(self._lows)
        stoch = 50.0 if hh == ll else 100.0 * (close - ll) / (hh - ll)
        v1 = 0.1 * (stoch - 50.0)
        v2 = _wma_next(self._v1_window, v1, int(self.config.smooth_length))
        if v2 is None:
            return None
        inv = (math.exp(2.0 * v2) - 1.0) / (math.exp(2.0 * v2) + 1.0)
        prev_inv = self._prev_inv
        self._prev_inv = inv
        self._inv = inv
        if prev_inv is None:
            return None
        return {"prev_inv": prev_inv, "inv": inv}

    def _trail_distances(self) -> tuple[float, float]:
        tick = self.instrument.price_increment.as_double()
        activation = float(self.config.trail_activation_pips) * tick
        offset = float(self.config.trail_offset_pips) * tick
        return max(activation, tick), max(offset, tick)

    def _clear_trail(self) -> None:
        self._vol_stop_price = 0.0
        self._trail_activation_dist = 0.0
        self._trail_offset_dist = 0.0
        self._entry_price = 0.0
        self._best_price = 0.0
        self._trail_active = False

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        if self.config.use_trailing_stop:
            self._init_trail(1 if side == OrderSide.BUY else -1, price)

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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._v1_window.clear()
        self._prev_inv = None
        self._inv = None
        self._clear_trail()
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
