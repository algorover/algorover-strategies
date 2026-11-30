from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-pivot-vol-pyramid-revert"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._avg_gain = gain
            self._avg_loss = loss
            return None
        self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
        self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0:
            self.value = 100.0 if self._avg_gain > 0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self._avg_gain = None
        self._avg_loss = None
        self._previous_close = None
        self.value = None


class RsiPivotVolPyramidRevertConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 20
    pivot_left: PositiveInt = 1
    pivot_right: PositiveInt = 1
    rsi_long_level0: PositiveFloat = 35.0
    rsi_long_level1: PositiveFloat = 30.0
    rsi_long_level2: PositiveFloat = 25.0
    rsi_long_level3: PositiveFloat = 20.0
    rsi_short_level0: PositiveFloat = 65.0
    rsi_short_level1: PositiveFloat = 70.0
    rsi_short_level2: PositiveFloat = 75.0
    rsi_short_level3: PositiveFloat = 80.0
    bar_size_mult0: PositiveFloat = 1.0
    bar_size_mult1: PositiveFloat = 0.8
    bar_size_mult2: PositiveFloat = 0.7
    bar_size_mult3: PositiveFloat = 0.5
    limit_perc0: PositiveFloat = 0.60
    limit_perc1: PositiveFloat = 0.40
    limit_perc2: PositiveFloat = 0.20
    limit_perc3: float = 0.0
    limit_perc4: float = 0.0
    minimum_pivot_distance_pct: float = 0.0
    bar_size_lookback: PositiveInt = 288
    max_open_legs: PositiveInt = 5
    leg_fraction: PositiveFloat = 0.06
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.648


class RsiPivotVolPyramidRevert(Strategy):
    """Multi-level RSI mean reversion with pivot volatility filter and pyramiding.

    FMZ index 3876 (多层级RSI回归交易策略与动态波动率调整-Multi-Level-RSI-Mean-Reversion-Strategy-with-Dynamic-Volatility-Adjustment.md).
    Executable Pine: RSI20 with tiered oversold/overbought and bar-body vs rolling highest
    body; pivot low/high filter; up to 5 pyramid legs; pivot-scaled take-profit exits.
    Source ``period: 1h`` (``basePeriod: 15m`` ignored) → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. The first leg is one managed
    ``order_fraction`` of ``initial_capital x leverage`` and each add leg is
    ``leg_fraction`` of the same budget (a bounded ``strategy_size_multiplier`` of
    ``leg_fraction / order_fraction``), both sized through the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing account-balance
    ``notional_fraction`` / ``leg_fraction``). Adds happen across bars only with nothing
    pending, so the snapshot counts every earlier leg; ``order_fraction + leg_fraction x
    (max_open_legs - 1)`` must fit the envelope. An opposite entry closes the position
    reduce-only first and opens only from ``on_position_closed`` once flat with nothing
    pending. Added ``stop_loss_pct`` loss exit from the actual average fill on completed
    bars; it (or a position without an average entry, e.g. after a restart) cancels
    open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiPivotVolPyramidRevertConfig) -> None:
        super().__init__(config)
        total = float(config.order_fraction) + float(config.leg_fraction) * (
            int(config.max_open_legs) - 1
        )
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if total > config.max_total_exposure_fraction:
            raise ValueError("order_fraction + leg_fraction x (max_open_legs - 1) exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._highs: deque[float] = deque(maxlen=int(config.pivot_left) + int(config.pivot_right) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.pivot_left) + int(config.pivot_right) + 2)
        self._body_sizes: deque[float] = deque(maxlen=int(config.bar_size_lookback))
        self._pivot_high = 0.0
        self._pivot_low = 0.0
        self._entry_pivot_low = 0.0
        self._entry_pivot_high = 0.0
        self._open_legs = 0
        self._prev_rsi: float | None = None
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

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = 1 if is_long else -1 if is_short else 0
        if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
            self._reset_legs()
            if self._latch_exit(side != 0):
                return
            is_long = is_short = False
        if state is None or self._has_pending():
            return
        if is_long and self._open_legs > 0:
            tp = self._long_tp(close)
            if tp is not None and close > tp:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_legs()
                is_long = False
        if is_short and self._open_legs > 0:
            tp = self._short_tp(close)
            if tp is not None and close < tp:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_legs()
                is_short = False
        if state["long_entry"] and not is_long:
            if is_short:
                # Close the short first; open the long only once actually flat.
                self._deferred_entry = (OrderSide.BUY, close, self._pivot_low)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._open_first_leg(OrderSide.BUY, close, self._pivot_low)
        elif state["long_add"] and is_long and self._open_legs < int(self.config.max_open_legs):
            if self._enter(OrderSide.BUY, close, initial=False):
                self._open_legs += 1
        if state["short_entry"] and not is_short:
            if is_long:
                # Close the long first; open the short only once actually flat.
                self._reset_legs()
                self._deferred_entry = (OrderSide.SELL, close, self._pivot_high)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._open_first_leg(OrderSide.SELL, close, self._pivot_high)
        elif state["short_add"] and is_short and self._open_legs < int(self.config.max_open_legs):
            if self._enter(OrderSide.SELL, close, initial=False):
                self._open_legs += 1

    def _open_first_leg(self, side: OrderSide, price: float, pivot: float) -> None:
        if side == OrderSide.BUY:
            self._entry_pivot_low = pivot
        else:
            self._entry_pivot_high = pivot
        if self._enter(side, price, initial=True):
            self._open_legs = 1

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, pivot = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._reset_legs()
        self._open_first_leg(side, price, pivot)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        body = abs(close - open_px)

        self._highs.append(high)
        self._lows.append(low)
        self._body_sizes.append(body)
        self._update_pivots()

        rsi = self._rsi.update(close)
        if rsi is None or len(self._body_sizes) < int(self.config.bar_size_lookback):
            return None

        max_body = max(self._body_sizes)
        long_bar = self._bar_tier_match(rsi, max_body, body, long=True)
        short_bar = self._bar_tier_match(rsi, max_body, body, long=False)

        long_entry = long_add = short_entry = short_add = False
        if trade and self._prev_rsi is not None:
            rsi_falling = rsi < self._prev_rsi
            rsi_rising = rsi > self._prev_rsi
            dist = float(self.config.minimum_pivot_distance_pct) / 100.0
            if self._open_legs == 0 and rsi_falling and long_bar:
                if close < self._pivot_low * (1.0 - dist):
                    long_entry = True
            elif self._open_legs > 0 and rsi_falling and long_bar and self.portfolio.is_net_long(
                self.config.instrument_id
            ):
                long_add = True

            if self._open_legs == 0 and rsi_rising and short_bar:
                if close > self._pivot_high * (1.0 + dist):
                    short_entry = True
            elif self._open_legs > 0 and rsi_rising and short_bar and self.portfolio.is_net_short(
                self.config.instrument_id
            ):
                short_add = True

        self._prev_rsi = rsi
        return {
            "long_entry": long_entry,
            "long_add": long_add,
            "short_entry": short_entry,
            "short_add": short_add,
        }

    def _rsi_long_levels(self) -> list[float]:
        return [
            float(self.config.rsi_long_level0),
            float(self.config.rsi_long_level1),
            float(self.config.rsi_long_level2),
            float(self.config.rsi_long_level3),
        ]

    def _rsi_short_levels(self) -> list[float]:
        return [
            float(self.config.rsi_short_level0),
            float(self.config.rsi_short_level1),
            float(self.config.rsi_short_level2),
            float(self.config.rsi_short_level3),
        ]

    def _bar_size_mults(self) -> list[float]:
        return [
            float(self.config.bar_size_mult0),
            float(self.config.bar_size_mult1),
            float(self.config.bar_size_mult2),
            float(self.config.bar_size_mult3),
        ]

    def _limit_percs(self) -> list[float]:
        return [
            float(self.config.limit_perc0),
            float(self.config.limit_perc1),
            float(self.config.limit_perc2),
            float(self.config.limit_perc3),
            float(self.config.limit_perc4),
        ]

    def _bar_tier_match(self, rsi: float, max_body: float, body: float, *, long: bool) -> bool:
        levels = self._rsi_long_levels() if long else self._rsi_short_levels()
        mults = self._bar_size_mults()
        for level, mult in zip(levels, mults, strict=True):
            threshold = max_body * mult
            if long and rsi < level and body >= threshold:
                return True
            if not long and rsi > level and body >= threshold:
                return True
        return False

    def _update_pivots(self) -> None:
        left = int(self.config.pivot_left)
        right = int(self.config.pivot_right)
        need = left + right + 1
        if len(self._highs) < need or len(self._lows) < need:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        pivot_idx = len(highs) - 1 - right
        window_highs = highs[pivot_idx - left : pivot_idx + right + 1]
        window_lows = lows[pivot_idx - left : pivot_idx + right + 1]
        center_high = highs[pivot_idx]
        center_low = lows[pivot_idx]
        if center_high == max(window_highs) and center_high > highs[pivot_idx - 1]:
            self._pivot_high = center_high
        if center_low == min(window_lows) and center_low < lows[pivot_idx - 1]:
            self._pivot_low = center_low

    def _long_tp(self, close: float) -> float | None:
        if self._open_legs <= 0 or self._entry_pivot_low <= 0.0:
            return None
        avg = self._avg_entry()
        if avg <= 0.0:
            return None
        percs = self._limit_percs()
        idx = min(self._open_legs - 1, len(percs) - 1)
        frac = percs[idx]
        return avg + (self._entry_pivot_low - avg) * frac

    def _short_tp(self, close: float) -> float | None:
        if self._open_legs <= 0 or self._entry_pivot_high <= 0.0:
            return None
        avg = self._avg_entry()
        if avg <= 0.0:
            return None
        percs = self._limit_percs()
        idx = min(self._open_legs - 1, len(percs) - 1)
        frac = percs[idx]
        return avg - (avg - self._entry_pivot_high) * frac

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _reset_legs(self) -> None:
        self._open_legs = 0
        self._entry_pivot_low = 0.0
        self._entry_pivot_high = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_required(self, side: int, bar: Bar) -> bool:
        avg = self._avg_entry()
        return stop_loss_hit(
            side, avg if avg > 0.0 else None, bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct),
        )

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

    def _enter(self, side: OrderSide, price: float, *, initial: bool) -> bool:
        multiplier = 1.0 if initial else float(self.config.leg_fraction) / float(self.config.order_fraction)
        quantity = self._qty(price, multiplier)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Size one leg from the Runtime snapshot; earlier legs are filled gross exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "strategy_size_multiplier": size_multiplier,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._highs.clear()
        self._lows.clear()
        self._body_sizes.clear()
        self._pivot_high = 0.0
        self._pivot_low = 0.0
        self._reset_legs()
        self._prev_rsi = None
        self._exit_pending = False
        self._deferred_entry = None
