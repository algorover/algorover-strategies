from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AdaptiveMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "kama-trend"


def kama_slope_pct(kama_now: float, kama_before: float) -> float:
    """Return percentage change of KAMA over the slope lookback window."""
    if kama_before <= 0.0:
        raise ValueError("kama_before must be positive")
    return (kama_now - kama_before) / kama_before * 100.0


def trend_signal(
    *,
    close: float,
    kama: float,
    slope_pct: float,
    min_slope_pct: float,
    allow_long: bool,
    allow_short: bool,
) -> str | None:
    """Return an entry direction when price and KAMA slope agree on a trend."""
    if close <= 0.0 or kama <= 0.0 or min_slope_pct < 0.0:
        return None
    if allow_long and close > kama and slope_pct >= min_slope_pct:
        return "LONG"
    if allow_short and close < kama and slope_pct <= -min_slope_pct:
        return "SHORT"
    return None


def exit_signal(
    *,
    close: float,
    kama: float,
    slope_pct: float,
    is_long: bool,
) -> bool:
    """Exit when price crosses back through KAMA or the slope reverses."""
    if close <= 0.0 or kama <= 0.0:
        return False
    if is_long:
        return close < kama or slope_pct < 0.0
    return close > kama or slope_pct > 0.0


def risk_exit(
    *,
    close: float,
    entry: float,
    is_long: bool,
    stop_loss_pct: float,
    take_profit_pct: float,
    hold_bars: int,
    max_hold_bars: int,
) -> bool:
    """Exit on stop-loss, take-profit, or max holding period."""
    if entry <= 0.0 or close <= 0.0:
        return False
    stop_ratio = stop_loss_pct / 100.0
    target_ratio = take_profit_pct / 100.0
    if is_long:
        stop_hit = close <= entry * (1.0 - stop_ratio)
        target_hit = close >= entry * (1.0 + target_ratio)
    else:
        stop_hit = close >= entry * (1.0 + stop_ratio)
        target_hit = close <= entry * (1.0 - target_ratio)
    return stop_hit or target_hit or hold_bars >= max_hold_bars


def decide_bar_action(
    *,
    close: float,
    kama: float,
    slope_pct: float,
    is_long: bool,
    is_short: bool,
    min_slope_pct: float,
    allow_long: bool,
    allow_short: bool,
    entry: float,
    stop_loss_pct: float,
    take_profit_pct: float,
    hold_bars: int,
    max_hold_bars: int,
    cooldown_remaining: int,
) -> str | None:
    """Decide the next action for a completed signal bar.

    Returns ``"exit"``, ``"enter_long"``, ``"enter_short"``, or ``None``.
    """
    if is_long or is_short:
        if risk_exit(
            close=close,
            entry=entry,
            is_long=is_long,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            hold_bars=hold_bars,
            max_hold_bars=max_hold_bars,
        ):
            return "exit"
        if exit_signal(close=close, kama=kama, slope_pct=slope_pct, is_long=is_long):
            return "exit"
        return None

    if cooldown_remaining > 0:
        return None

    direction = trend_signal(
        close=close,
        kama=kama,
        slope_pct=slope_pct,
        min_slope_pct=min_slope_pct,
        allow_long=allow_long,
        allow_short=allow_short,
    )
    if direction == "LONG":
        return "enter_long"
    if direction == "SHORT":
        return "enter_short"
    return None


class KamaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Kaufman adaptive moving average trend-following configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    period_er: PositiveInt = 10
    period_alpha_fast: PositiveInt = 2
    period_alpha_slow: PositiveInt = 30
    slope_lookback_bars: PositiveInt = 5
    min_slope_pct: PositiveFloat = 0.15
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 6.0
    max_hold_bars: PositiveInt = 48
    cooldown_bars: PositiveInt = 3
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KamaTrend(Strategy):
    """Trend-follow with Kaufman's adaptive moving average (KAMA / AMA).

    Entries require the completed close to sit on the same side of the prior
    KAMA value as a sufficiently steep KAMA slope. Quiet markets keep the AMA
    nearly flat, so the slope filter blocks noise. Exits use KAMA cross /
    slope reversal plus stop-loss, take-profit, and max-hold caps.

    Managed runtime: one position sized by the shared capital-fraction decision
    against the Runtime exposure snapshot (current equity, open position and
    reserved opening orders). Every exit cancels open orders and latches a
    reduce-only close until the position is actually flat with nothing pending; an
    open position without a known entry price is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 exposure snapshot, explicit
    max_equivalent_leverage, stop bounds and exit latch.
    """

    def __init__(self, config: KamaTrendConfig) -> None:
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

        self.kama = AdaptiveMovingAverage(
            config.period_er,
            config.period_alpha_fast,
            config.period_alpha_slow,
        )
        # Keep prior completed-bar KAMA values so slope/entry never use the
        # just-updated value from the current bar (look-ahead avoidance).
        history = config.slope_lookback_bars + 2
        self._kama_history: deque[float] = deque(maxlen=history)
        self._entry_reference = 0.0
        self._hold_bars = 0
        self._cooldown_remaining = 0
        self._exit_pending = False
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.period_alpha_fast >= self.config.period_alpha_slow:
            raise ValueError("period_alpha_fast must be less than period_alpha_slow")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not self.config.allow_long and not self.config.allow_short:
            raise ValueError("allow_long and allow_short must enable at least one side")

    def _validate_warmup(self) -> None:
        required_bars = max(
            self.config.period_er,
            self.config.period_alpha_slow,
            self.config.slope_lookback_bars + 1,
        )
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        lookback = self.config.slope_lookback_bars
        history_ready = (
            self.kama.initialized
            and len(self._kama_history) > lookback
            and self._kama_history[-1] > 0.0
            and self._kama_history[-1 - lookback] > 0.0
        )
        prior_kama = self._kama_history[-1] if self._kama_history else 0.0
        prior_kama_before = (
            self._kama_history[-1 - lookback] if len(self._kama_history) > lookback else 0.0
        )
        self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        elif in_position and (self._average_entry_price() or self._entry_reference) <= 0.0:
            # Restart without a strategy position record: close rather than hold unprotected.
            self._cooldown_remaining = self.config.cooldown_bars
            self._latch_exit(True)
            return
        if not history_ready:
            return
        if self._has_pending_orders():
            return

        close = bar.close.as_double()
        slope = kama_slope_pct(prior_kama, prior_kama_before)

        if is_long or is_short:
            self._hold_bars += 1
        else:
            self._reset_flat_state()
            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1

        action = decide_bar_action(
            close=close,
            kama=prior_kama,
            slope_pct=slope,
            is_long=is_long,
            is_short=is_short,
            min_slope_pct=float(self.config.min_slope_pct),
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
            entry=self._average_entry_price() or self._entry_reference,
            stop_loss_pct=float(self.config.stop_loss_pct),
            take_profit_pct=float(self.config.take_profit_pct),
            hold_bars=self._hold_bars,
            max_hold_bars=self.config.max_hold_bars,
            cooldown_remaining=0 if (is_long or is_short) else self._cooldown_remaining,
        )
        if action == "exit":
            self._cooldown_remaining = self.config.cooldown_bars
            self._reset_flat_state()
            self._latch_exit(True)
            return
        if action == "enter_long":
            self._enter(OrderSide.BUY, close)
            return
        if action == "enter_short":
            self._enter(OrderSide.SELL, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.kama.update_raw(close)
        if self.kama.initialized and self.kama.value > 0.0:
            self._kama_history.append(self.kama.value)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_reference = price
        self._hold_bars = 0
        self.submit_order(order)

    def _position_quantity(self, price: float):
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

    def _reset_flat_state(self) -> None:
        if self._hold_bars > 0 or self._entry_reference != 0.0:
            self._hold_bars = 0
            self._entry_reference = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self.kama.reset()
        self._kama_history.clear()
        self._entry_reference = 0.0
        self._hold_bars = 0
        self._cooldown_remaining = 0
        self._exit_pending = False
