from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineSupertrend:
    """Pine-compatible Supertrend with Wilder ATR smoothing."""

    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction = 0

    def update(self, high: float, low: float, close: float) -> int:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return 0
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        midpoint = (high + low) / 2.0
        upper_band = midpoint + self.factor * self.atr
        lower_band = midpoint - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.supertrend = lower_band if direction == -1 else upper_band
        self.direction = direction
        return direction

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


class _PineRsi:
    """Wilder RSI matching Pine initialization and recursive smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self.__init__(self.period)


def signal_from_values(
    chart_direction: int,
    hourly_direction: int,
    rsi: float | None,
    long_threshold: float,
    short_threshold: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long exit, and short exit flags."""
    if rsi is None:
        return False, False, False, False
    long_entry = chart_direction == 1 and hourly_direction == 1 and rsi > long_threshold
    short_entry = chart_direction == -1 and hourly_direction == -1 and rsi < short_threshold
    return long_entry, short_entry, chart_direction == -1, chart_direction == 1


STRATEGY_SLUG = "dual-timeframe-supertrend-rsi"


class DualTimeframeSupertrendRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    rsi_period: PositiveInt = 14
    rsi_long_threshold: float = 60.0
    rsi_short_threshold: float = 40.0
    system_mode: str = "Intraday"
    target_mode: str = "Off"
    target1_value: PositiveFloat = 10.0
    target2_value: PositiveFloat = 20.0
    stoploss_mode: str = "Off"
    stoploss_value: PositiveFloat = 10.0
    trail_stoploss_mode: str = "Off"
    trail_stoploss_value: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualTimeframeSupertrendRsi(Strategy):
    """FMZ 472939 port using its effective one-hour chart semantics.

    Although the source labels one Supertrend as five-minute, it calculates that
    value directly on the one-hour chart. Its requested 60-minute Supertrend is
    therefore fed the same closed bars. The source also leaves its session check
    permanently true and supplies no trailing activation price, so those inputs
    do not alter orders.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (the source stop defaults to
    Off) closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending; source target/stop exits use the same latch.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualTimeframeSupertrendRsiConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.rsi_short_threshold >= config.rsi_long_threshold:
            raise ValueError("rsi_short_threshold must be below rsi_long_threshold")
        for value, allowed, name in (
            (config.system_mode, {"Intraday", "Positional"}, "system_mode"),
            (config.target_mode, {"Off", "Points", "%"}, "target_mode"),
            (config.stoploss_mode, {"Off", "Points", "%"}, "stoploss_mode"),
            (config.trail_stoploss_mode, {"Off", "Points", "%"}, "trail_stoploss_mode"),
        ):
            if value not in allowed:
                raise ValueError(f"Unsupported {name}: {value}")
        self.instrument: Instrument | None = None
        self._chart_supertrend = _PineSupertrend(
            int(config.atr_period), float(config.supertrend_factor)
        )
        self._hourly_supertrend = _PineSupertrend(
            int(config.atr_period), float(config.supertrend_factor)
        )
        self._rsi = _PineRsi(int(config.rsi_period))
        self._target_price = 0.0
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._protective_exit_hit(bar, is_long=is_long):
            # Source target/stop: exit before updating indicators, as the source does.
            self._clear_protection()
            self._latch_exit(True)
            return

        long_entry, short_entry, long_exit, short_exit = self._advance(bar)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._clear_protection()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        closing = False
        if is_long and long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_protection()
            is_long, closing = False, True
        elif is_short and short_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_protection()
            is_short, closing = False, True

        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if side is not None:
            if closing or is_long or is_short:
                # Close the opposite position first; open only once actually flat.
                if is_long or is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_protection()
                self._deferred_entry = (side, close)
                return
            self._open(side, close)
        elif is_long:
            self._set_protection(OrderSide.BUY, close)
        elif is_short:
            self._set_protection(OrderSide.SELL, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, close: float) -> None:
        self._enter(side, close)
        self._set_protection(side, close)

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

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        chart_direction = self._chart_supertrend.update(high, low, close)
        hourly_direction = self._hourly_supertrend.update(high, low, close)
        rsi = self._rsi.update(close)
        return signal_from_values(
            chart_direction,
            hourly_direction,
            rsi,
            float(self.config.rsi_long_threshold),
            float(self.config.rsi_short_threshold),
        )

    def _set_protection(self, side: OrderSide, close: float) -> None:
        if self.config.target_mode == "Points":
            distance = (
                float(self.config.target1_value)
                if side == OrderSide.BUY
                else float(self.config.target2_value)
            )
            self._target_price = close + distance if side == OrderSide.BUY else close - distance
        elif self.config.target_mode == "%":
            percent = (
                float(self.config.target1_value)
                if side == OrderSide.BUY
                else float(self.config.target2_value)
            )
            multiplier = 1.0 + percent / 100.0 if side == OrderSide.BUY else 1.0 - percent / 100.0
            self._target_price = close * multiplier
        else:
            self._target_price = 0.0

        if self.config.stoploss_mode == "Points":
            distance = float(self.config.stoploss_value)
            self._stop_price = close - distance if side == OrderSide.BUY else close + distance
        elif self.config.stoploss_mode == "%":
            percent = float(self.config.stoploss_value) / 100.0
            self._stop_price = close * (1.0 - percent if side == OrderSide.BUY else 1.0 + percent)
        else:
            self._stop_price = 0.0

    def _protective_exit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return (self._target_price > 0.0 and high >= self._target_price) or (
                self._stop_price > 0.0 and low <= self._stop_price
            )
        return (self._target_price > 0.0 and low <= self._target_price) or (
            self._stop_price > 0.0 and high >= self._stop_price
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                )
            )

    def _quantity(self, price: float):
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

    def _clear_protection(self) -> None:
        self._target_price = 0.0
        self._stop_price = 0.0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self._chart_supertrend.reset()
        self._hourly_supertrend.reset()
        self._rsi.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_protection()
