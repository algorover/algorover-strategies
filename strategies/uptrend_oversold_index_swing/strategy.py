from __future__ import annotations

from collections import deque
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "uptrend-oversold-index-swing"


def crossed_above(previous: float | None, current: float | None, level: float = 1.0) -> bool:
    """Return whether a completed series crossed strictly above a level."""
    return previous is not None and current is not None and previous <= level < current


def entry_signal(
    *,
    previous_oversold_ratio: float | None,
    oversold_ratio: float | None,
    previous_trend_ratio: float | None,
    trend_ratio: float | None,
    trading_mode: str,
) -> bool:
    """Return the source-compatible long entry signal for a completed bar."""
    if trading_mode == "Always Buy":
        return True
    return crossed_above(previous_oversold_ratio, oversold_ratio) or crossed_above(
        previous_trend_ratio,
        trend_ratio,
    )


def stop_price(
    *,
    previous_stop: float,
    bar_high: float,
    entry_price: float,
    risk_capital_pct: float,
    leverage: float,
    use_trailing_stop: bool,
) -> float:
    """Return the next long stop price after processing a completed bar."""
    factor = 1.0 - risk_capital_pct / 100.0 / leverage
    candidate = bar_high * factor if use_trailing_stop else entry_price * factor
    return max(previous_stop, candidate) if use_trailing_stop else candidate


def take_profit_hit(
    *,
    close: float,
    entry_price: float,
    risk_capital_pct: float,
    leverage: float,
    take_profit_factor: float,
    use_take_profit: bool,
) -> bool:
    """Return whether the source's strict close-based take-profit condition fired."""
    if not use_take_profit:
        return False
    risk_fraction = risk_capital_pct / 100.0 / leverage
    return close > entry_price * (1.0 + risk_fraction * take_profit_factor)


class ScoreEngine:
    """Maintain the 21 EMA/SMA votes and the smoothed score ratios.

    ``update`` returns ``(oversold_ratio, trend_ratio)``. Either value is
    ``None`` until its denominator and rolling score average are available.
    """

    def __init__(self, score_lookback_distance: int) -> None:
        self.score_lookback_distance = score_lookback_distance
        self._ema_values: list[float | None] = [None] * 21
        self._close_windows = [deque(maxlen=period) for period in range(1, 22)]
        self._score_ema: float | None = None
        self._score_window: deque[float] = deque(maxlen=score_lookback_distance)

    def update(self, close: float) -> tuple[float | None, float | None]:
        """Update all source indicators and return both completed-bar ratios."""
        score = 0
        for index, period in enumerate(range(1, 22)):
            previous = self._ema_values[index]
            alpha = 2.0 / (period + 1.0)
            ema = close if previous is None else alpha * close + (1.0 - alpha) * previous
            self._ema_values[index] = ema

            window = self._close_windows[index]
            window.append(close)
            if len(window) == period and ema / (sum(window) / period) > 1.0:
                score += 1

        score_value = float(score)
        score_alpha = 2.0 / (self.score_lookback_distance + 1.0)
        self._score_ema = (
            score_value
            if self._score_ema is None
            else score_alpha * score_value + (1.0 - score_alpha) * self._score_ema
        )
        self._score_window.append(score_value)
        if len(self._score_window) < self.score_lookback_distance:
            return None, None

        score_sma = sum(self._score_window) / self.score_lookback_distance
        if self._score_ema <= 0.0 or score_sma <= 0.0:
            return None, None
        return score_sma / self._score_ema, self._score_ema / score_sma

    def reset(self) -> None:
        """Clear all recursive and rolling indicator state."""
        self._ema_values = [None] * 21
        for window in self._close_windows:
            window.clear()
        self._score_ema = None
        self._score_window.clear()


class UptrendOversoldIndexSwingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ I11L Hypertrend migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "8-HOUR-LAST-EXTERNAL"
    trading_mode: str = "Oversold or Trend"
    use_trailing_stop: bool = True
    use_take_profit: bool = True
    score_lookback_distance: PositiveInt = 20
    risk_capital_pct: PositiveFloat = 3.0
    take_profit_factor: PositiveFloat = 1.2
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class UptrendOversoldIndexSwing(Strategy):
    """Trade long on an uptrend or oversold score crossover.

    The score compares EMA and SMA values for periods 1 through 21. A
    position uses the source's high-water trailing stop and strict close-based
    profit target. New entries remain limited to one position cycle per UTC
    calendar day, matching Binance bar timestamps.

    V3: entries are sized from initial capital under the Runtime exposure cap
    (no compounding), stop exits latch reduce-only closes, and a restart
    rebuilds the initial stop from ``avg_px_open``.
    """

    def __init__(self, config: UptrendOversoldIndexSwingConfig) -> None:
        super().__init__(config)
        self._validate_config()

        self.instrument: Instrument | None = None
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self._validate_warmup()

        self._scores = ScoreEngine(config.score_lookback_distance)
        self._previous_oversold_ratio: float | None = None
        self._previous_trend_ratio: float | None = None
        self._active_stop = 0.0
        self._entry_reference = 0.0
        self._locked_entry_day: date | None = None
        self._was_long = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        if self.config.trading_mode not in {"Oversold or Trend", "Always Buy"}:
            raise ValueError("trading_mode must be 'Oversold or Trend' or 'Always Buy'")
        if self.config.risk_capital_pct / self.config.leverage >= 100.0:
            raise ValueError("risk_capital_pct divided by leverage must be less than 100")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.risk_capital_pct < 0.1:
            raise ValueError("risk_capital_pct must be >= 0.1")

    def _validate_warmup(self) -> None:
        required_bars = 21 + self.config.score_lookback_distance - 1
        required = self.signal_bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_scores(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        (
            previous_oversold_ratio,
            oversold_ratio,
            previous_trend_ratio,
            trend_ratio,
        ) = self._update_scores(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        bar_day = bar.ts_event // 1_000_000_000
        current_day = datetime.fromtimestamp(bar_day, tz=timezone.utc).date()
        if self._locked_entry_day != current_day:
            self._locked_entry_day = None
        # Pine locks the day whenever the observed position size changes,
        # including fills from an order submitted on the preceding bar.
        if is_long != self._was_long:
            self._locked_entry_day = current_day
        self._was_long = is_long

        if self._exit_pending and self._latch_exit(is_long):
            return
        if self._has_pending():
            return

        if is_long:
            self._manage_position(bar, current_day)
            return

        self._reset_position_state()
        should_enter = entry_signal(
            previous_oversold_ratio=previous_oversold_ratio,
            oversold_ratio=oversold_ratio,
            previous_trend_ratio=previous_trend_ratio,
            trend_ratio=trend_ratio,
            trading_mode=self.config.trading_mode,
        )
        if should_enter and self._locked_entry_day is None:
            self._enter_long(bar.close.as_double(), current_day)

    def _update_scores(
        self,
        close: float,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        """Update scores and return previous/current values for both ratios."""
        previous_oversold = self._previous_oversold_ratio
        previous_trend = self._previous_trend_ratio
        oversold_ratio, trend_ratio = self._scores.update(close)
        self._previous_oversold_ratio = oversold_ratio
        self._previous_trend_ratio = trend_ratio
        return previous_oversold, oversold_ratio, previous_trend, trend_ratio

    def _manage_position(self, bar: Bar, current_day: date) -> None:
        entry = self._average_entry_price()
        if entry is None or entry <= 0.0:
            # Net long without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(True)
            return

        # A stop calculated at this close becomes active for the next bar.
        # Only the stop submitted from a prior completed bar can be hit now.
        existing_stop = self._active_stop
        if existing_stop <= 0.0 and self._entry_reference <= 0.0:
            # Restart: no recorded stop state; rebuild the initial stop from the actual fill.
            existing_stop = entry * (
                1.0 - float(self.config.risk_capital_pct) / 100.0 / float(self.config.leverage)
            )
        stop_hit = existing_stop > 0.0 and bar.low.as_double() <= existing_stop
        target_hit = take_profit_hit(
            close=bar.close.as_double(),
            entry_price=entry,
            risk_capital_pct=float(self.config.risk_capital_pct),
            leverage=float(self.config.leverage),
            take_profit_factor=float(self.config.take_profit_factor),
            use_take_profit=self.config.use_take_profit,
        )
        self._active_stop = stop_price(
            previous_stop=existing_stop,
            bar_high=bar.high.as_double(),
            entry_price=entry,
            risk_capital_pct=float(self.config.risk_capital_pct),
            leverage=float(self.config.leverage),
            use_trailing_stop=self.config.use_trailing_stop,
        )
        if stop_hit:
            self._latch_exit(True)
            self._locked_entry_day = current_day
        elif target_hit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._locked_entry_day = current_day

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter_long(self, price: float, current_day: date) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._entry_reference = price
        self._locked_entry_day = current_day
        self.submit_order(order)

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _reset_position_state(self) -> None:
        self._active_stop = 0.0
        self._entry_reference = 0.0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._scores.reset()
        self._previous_oversold_ratio = None
        self._previous_trend_ratio = None
        self._locked_entry_day = None
        self._was_long = False
        self._reset_position_state()
