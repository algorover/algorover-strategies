from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "low-scanner-smart-tracking-method"


def _wma(values: deque[float], period: int) -> float | None:
    """Return the Pine-compatible weighted mean of the latest period."""
    if len(values) < period:
        return None
    window = list(values)[-period:]
    denominator = period * (period + 1) / 2
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def _linreg(values: deque[float], length: int) -> float | None:
    """Return Pine linreg(source, length, 0) at the newest sample."""
    if len(values) < length:
        return None
    window = list(values)[-length:]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    numerator = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(window))
    denominator = sum((index - x_mean) ** 2 for index in range(length))
    slope = numerator / denominator if denominator else 0.0
    return y_mean + slope * x_mean


class _PineEma:
    """Small SMA-seeded EMA matching Pine's warm-up behavior."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


def _crossed_above(previous_left: float | None, previous_right: float | None, left: float, right: float) -> bool:
    """Return true only for a strict upward crossover between two samples."""
    return previous_left is not None and previous_right is not None and previous_left <= previous_right and left > right


class LowScannerSmartTrackingMethodConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    scanner_minutes: PositiveInt = 1440
    scanner_ema_minutes: PositiveInt = 60
    hull_period: PositiveInt = 24
    hull_shift: PositiveInt = 1
    linreg_length: PositiveInt = 25
    stop_loss_pct: PositiveFloat = 25.0
    take_profit_1_pct: PositiveFloat = 0.5
    take_profit_2_pct: PositiveFloat = 1.0
    take_profit_3_pct: PositiveFloat = 1.5
    take_profit_4_pct: PositiveFloat = 2.0
    exit_1_pct: PositiveFloat = 25.0
    exit_2_pct: PositiveFloat = 25.0
    exit_3_pct: PositiveFloat = 25.0
    warmup_days: PositiveInt = 180
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class LowScannerSmartTrackingMethod(Strategy):
    """Long-only FMZ 430758 low scanner and weekly Hull tracking strategy.

    The source runs on three-minute bars. Its low scanner uses a weekly step
    close, one-period RSI, a seven-day WMA, and a seven-hour EMA. A long entry
    occurs when the inverted scanner crosses zero or linear regression crosses
    above the shifted weekly Hull-derived series. Four percentage targets close
    successive tranches, while every remaining tranche shares the same stop.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. Partial targets are reduce-only
    and never exceed the actual open quantity; the final target closes the remainder.
    After a restart an open long without recorded entry state is rebuilt from the
    cached position ``avg_px_open`` and current quantity at stage 0, and a net position
    without a strategy position record is closed. A stop breach cancels open orders
    and closes reduce-only through a persistent latch until actually flat with nothing
    pending, with no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart-safe exit
    state, stop latch.
    """

    def __init__(self, config: LowScannerSmartTrackingMethodConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.exit_1_pct + config.exit_2_pct + config.exit_3_pct >= 100.0:
            raise ValueError("the first three exit percentages must total less than 100")
        if int(config.hull_period) < 6:
            raise ValueError("hull_period must be at least 6")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bar_minutes = self._bar_minutes(config.bar_type)
        scanner_wma_period = max(1, int(config.scanner_minutes) // bar_minutes * 7)
        scanner_ema_period = max(1, int(config.scanner_ema_minutes) // bar_minutes * 7)
        self._scanner_values: deque[float] = deque(maxlen=scanner_wma_period + 2)
        self._scanner_wma_period = scanner_wma_period
        self._scanner_ema = _PineEma(scanner_ema_period)
        self._closes: deque[float] = deque(maxlen=int(config.linreg_length) + 2)
        self._weekly_closes: deque[float] = deque(maxlen=int(config.hull_period) * 3)
        self._weekly_hull_inputs: deque[float] = deque(maxlen=int(config.hull_period) * 3)
        self._weekly_hull_outputs: deque[float] = deque(maxlen=int(config.hull_shift) + 2)
        self._week_key: tuple[int, int] | None = None
        self._last_close: float | None = None
        self._step_close: float | None = None
        self._cumulative_flow = 0.0
        self._previous_inverted: float | None = None
        self._previous_linreg: float | None = None
        self._previous_hull: float | None = None
        self._entry_price: float | None = None
        self._entry_quantity: float | None = None
        self._exit_stage = 0
        self._exit_pending = False

    @staticmethod
    def _bar_minutes(bar_type: BarType) -> int:
        text = str(bar_type)
        marker = text.split("-")
        if len(marker) < 4 or marker[-3] != "MINUTE":
            raise ValueError("bar_type must use minute aggregation")
        return int(marker[-4])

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
        signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long:
            self._entry_price = None
            self._entry_quantity = None
            self._exit_stage = 0

        stop_hit = False
        if is_long and (self._entry_price is None or self._entry_quantity is None):
            stop_hit = not self._rebuild_entry_state()
        if not stop_hit and is_long:
            assert self._entry_price is not None
            stop_level = self._entry_price * (100.0 - float(self.config.stop_loss_pct))
            stop_hit = bar.low.as_double() * 100.0 <= stop_level
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if is_long and self._handle_exit(bar):
            return
        if signal and not is_long and not self._has_pending():
            self._enter(bar.close.as_double())

    def _rebuild_entry_state(self) -> bool:
        """Restart path: rebuild entry from the cached position; False when unprotectable."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        quantity = float(positions[0].quantity)
        if entry <= 0.0 or quantity <= 0.0:
            return False
        self._entry_price = entry
        self._entry_quantity = quantity
        self._exit_stage = 0
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._exit_stage = 4
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar) -> bool:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        week = datetime.fromtimestamp(int(bar.ts_event) / 1_000_000_000, tz=timezone.utc).isocalendar()
        week_key = (week.year, week.week)

        if self._week_key is None:
            self._week_key = week_key
            self._step_close = close
        elif week_key != self._week_key:
            if self._last_close is not None:
                self._append_completed_week(self._last_close)
            previous_step = self._step_close
            self._step_close = close
            if previous_step is not None:
                self._cumulative_flow += (close - previous_step) * volume
            self._week_key = week_key

        # Pine RSI with length one is 100 for non-negative changes and 0 for negative changes.
        previous_flow = getattr(self, "_last_cumulative_flow", self._cumulative_flow)
        scanner_rsi = 0.0 if self._cumulative_flow < previous_flow else 100.0
        self._last_cumulative_flow = self._cumulative_flow
        self._scanner_values.append(scanner_rsi)
        scanner_wma = _wma(self._scanner_values, self._scanner_wma_period)
        inverted = None
        if scanner_wma is not None and len(self._scanner_values) >= 2:
            previous_rsi = list(self._scanner_values)[-2]
            previous_wma = _wma(deque(list(self._scanner_values)[:-1]), self._scanner_wma_period)
            if previous_wma is not None:
                ema_value = self._scanner_ema.update(previous_rsi - previous_wma)
                if ema_value is not None:
                    inverted = -ema_value

        self._closes.append(close)
        linear_regression = _linreg(self._closes, int(self.config.linreg_length))
        shifted_hull = self._shifted_weekly_hull()
        scanner_signal = (
            inverted is not None
            and self._previous_inverted is not None
            and self._previous_inverted <= 0.0
            and inverted > 0.0
        )
        hull_signal = (
            linear_regression is not None
            and shifted_hull is not None
            and _crossed_above(self._previous_linreg, self._previous_hull, linear_regression, shifted_hull)
        )
        if inverted is not None:
            self._previous_inverted = inverted
        if linear_regression is not None and shifted_hull is not None:
            self._previous_linreg = linear_regression
            self._previous_hull = shifted_hull
        self._last_close = close
        return scanner_signal or hull_signal

    def _append_completed_week(self, close: float) -> None:
        self._weekly_closes.append(close)
        period = int(self.config.hull_period) // 2
        first = _wma(self._weekly_closes, max(1, period // 3))
        second = _wma(self._weekly_closes, max(1, period // 2))
        third = _wma(self._weekly_closes, period)
        if first is None or second is None or third is None:
            return
        self._weekly_hull_inputs.append(first * 3.0 - second - third)
        output = _wma(self._weekly_hull_inputs, period)
        if output is not None:
            self._weekly_hull_outputs.append(output)

    def _shifted_weekly_hull(self) -> float | None:
        shift = int(self.config.hull_shift)
        if len(self._weekly_hull_outputs) <= shift:
            return None
        return list(self._weekly_hull_outputs)[-(shift + 1)]

    def _handle_exit(self, bar: Bar) -> bool:
        """Staged reduce-only take-profits; the stop is handled by the exit latch."""
        assert self._entry_price is not None
        high = bar.high.as_double()
        targets = (
            self.config.take_profit_1_pct,
            self.config.take_profit_2_pct,
            self.config.take_profit_3_pct,
            self.config.take_profit_4_pct,
        )
        reached = self._exit_stage
        for index, target in enumerate(targets, start=1):
            if high >= self._entry_price * (1.0 + target / 100.0):
                reached = index
        if reached <= self._exit_stage or self._has_pending():
            return False
        if self._submit_partial_exit(reached):
            self._exit_stage = reached
            return True
        return False

    def _submit_partial_exit(self, reached_stage: int) -> bool:
        assert self.instrument is not None and self._entry_quantity is not None
        if reached_stage >= 4:
            # Final target closes whatever remains so no rounding dust stays open.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        fractions = (
            self.config.exit_1_pct,
            self.config.exit_2_pct,
            self.config.exit_3_pct,
            100.0 - self.config.exit_1_pct - self.config.exit_2_pct - self.config.exit_3_pct,
        )
        percent = sum(fractions[self._exit_stage:reached_stage]) / 100.0
        raw_quantity = min(self._entry_quantity * percent, self._open_quantity())
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return sum(float(position.quantity) for position in positions)

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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

    def on_order_filled(self, event) -> None:
        if event.order_side != OrderSide.BUY:
            return
        fill_price = event.last_px.as_double()
        fill_quantity = event.last_qty.as_double()
        if self._entry_price is None or self._entry_quantity is None:
            self._entry_price = fill_price
            self._entry_quantity = fill_quantity
            return
        total_quantity = self._entry_quantity + fill_quantity
        self._entry_price = (
            self._entry_price * self._entry_quantity + fill_price * fill_quantity
        ) / total_quantity
        self._entry_quantity = total_quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._scanner_values.clear()
        self._scanner_ema.reset()
        self._closes.clear()
        self._weekly_closes.clear()
        self._weekly_hull_inputs.clear()
        self._weekly_hull_outputs.clear()
        self._week_key = None
        self._last_close = None
        self._step_close = None
        self._cumulative_flow = 0.0
        self._last_cumulative_flow = 0.0
        self._previous_inverted = None
        self._previous_linreg = None
        self._previous_hull = None
        self._entry_price = None
        self._entry_quantity = None
        self._exit_stage = 0
        self._exit_pending = False
