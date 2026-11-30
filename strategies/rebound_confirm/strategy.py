from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderCancelRejected
from nautilus_trader.model.events import OrderCanceled
from nautilus_trader.model.events import OrderDenied
from nautilus_trader.model.events import OrderExpired
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import OrderRejected
from nautilus_trader.model.events import PositionChanged
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rebound-confirm"

class ReboundState(str, Enum):
    SEEKING = "SEEKING"
    ARMED = "ARMED"
    ENTRY_PENDING = "ENTRY_PENDING"
    LONG = "LONG"
    EXIT_PENDING = "EXIT_PENDING"
    COOLDOWN = "COOLDOWN"
    LOSS_PAUSE = "LOSS_PAUSE"


class ReboundConfirmConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for a right-side confirmed bottom rebound."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    rsi_period: PositiveInt = 14
    rsi_oversold: PositiveFloat = 25.0
    rsi_recovery: PositiveFloat = 50.0
    ema_period: PositiveInt = 9
    trend_ema_period: PositiveInt = 250
    max_trend_discount_pct: PositiveFloat = 0.065
    trend_pullback_rsi: PositiveFloat = 35.0
    trend_pullback_drawdown_pct: PositiveFloat = 0.03
    atr_period: PositiveInt = 14
    drawdown_lookback: PositiveInt = 48
    min_drawdown_pct: PositiveFloat = 0.08
    bottom_close_location: PositiveFloat = 0.35
    breakout_lookback: PositiveInt = 3
    confirm_window_bars: PositiveInt = 12
    min_rebound_atr: PositiveFloat = 1.0
    invalidation_atr: PositiveFloat = 0.5
    stop_buffer_atr: PositiveFloat = 0.5
    min_stop_atr: PositiveFloat = 0.5
    max_stop_atr: PositiveFloat = 3.0
    max_entry_slippage_atr: PositiveFloat = 0.25
    risk_fraction: PositiveFloat = 0.035
    breakeven_trigger_r: PositiveFloat = 1.5
    trailing_trigger_r: PositiveFloat = 2.0
    trailing_atr: PositiveFloat = 2.0
    take_profit_r: PositiveFloat = 4.0
    ema_exit_bars: PositiveInt = 3
    max_hold_bars: PositiveInt = 72
    cooldown_bars: PositiveInt = 6
    max_consecutive_losses: PositiveInt = 3
    loss_pause_bars: PositiveInt = 24
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 3.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


def drawdown_from_high(prior_high: float, close: float) -> float:
    if prior_high <= 0.0:
        return 0.0
    return max(0.0, (prior_high - close) / prior_high)


def bar_close_location(high: float, low: float, close: float, price_tick: float) -> float:
    return (close - low) / max(high - low, price_tick)


def rebound_candidate_kind(
    *,
    rsi: float,
    drawdown: float,
    close_location: float,
    close: float,
    trend_ema: float,
    rsi_oversold: float,
    min_drawdown_pct: float,
    trend_pullback_rsi: float,
    trend_pullback_drawdown_pct: float,
    max_close_location: float,
) -> str | None:
    """Classify a completed bar without reading future or mutable strategy state."""
    if close_location > max_close_location:
        return None
    if rsi <= rsi_oversold and drawdown >= min_drawdown_pct:
        return "deep_rebound"
    if (
        rsi <= trend_pullback_rsi
        and drawdown >= trend_pullback_drawdown_pct
        and close >= trend_ema
    ):
        return "trend_pullback"
    return None


def notional_limit_exceeded(
    *,
    quantity: float,
    price: float,
    multiplier: float,
    equity: float,
    max_notional_fraction: float,
) -> bool:
    if quantity <= 0.0 or price <= 0.0 or multiplier <= 0.0 or equity <= 0.0:
        return True
    return quantity * price * multiplier > equity * max_notional_fraction


class ReboundConfirm(Strategy):
    """Buy a bottom rebound only after price and momentum confirm on the right side.

    Changelog 2026-09-26: Strategy Refactor V3. The single long is sized by the
    shared managed capital-fraction decision against the Runtime exposure
    snapshot. The legacy notional cap ``max_notional_fraction`` 3.0 of account
    equity maps to ``leverage`` 3 x ``order_fraction`` 1.0 of initial capital,
    and the ATR risk sizing (``risk_fraction`` of initial capital per unit of
    stop distance) is kept as a bounded ``strategy_size_multiplier`` in (0, 1]
    of that budget. Entries are rejected while current equity cannot hold the
    target notional. The existing ATR stop, breakeven/trailing stop, take
    profit, time stop and loss pause are unchanged; an existing position at
    start is still refused and closed reduce-only through ``on_stop``.
    """

    def __init__(self, config: ReboundConfirmConfig) -> None:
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

        self.rsi = RelativeStrengthIndex(config.rsi_period)
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.trend_ema = ExponentialMovingAverage(config.trend_ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self._drawdown_highs: deque[float] = deque(maxlen=config.drawdown_lookback)
        self._breakout_highs: deque[float] = deque(maxlen=config.breakout_lookback)
        self._reset_runtime_state()

    def _validate_config(self) -> None:
        c = self.config
        if not 0.0 < c.rsi_oversold < c.rsi_recovery < 100.0:
            raise ValueError("Require 0 < rsi_oversold < rsi_recovery < 100")
        if c.bottom_close_location > 1.0:
            raise ValueError("bottom_close_location must be <= 1")
        if c.min_drawdown_pct > 1.0:
            raise ValueError("min_drawdown_pct must be <= 1")
        if c.max_trend_discount_pct > 1.0:
            raise ValueError("max_trend_discount_pct must be <= 1")
        if not c.rsi_oversold < c.trend_pullback_rsi < c.rsi_recovery:
            raise ValueError("Require rsi_oversold < trend_pullback_rsi < rsi_recovery")
        if c.trend_pullback_drawdown_pct > c.min_drawdown_pct:
            raise ValueError("trend_pullback_drawdown_pct must be <= min_drawdown_pct")
        if min(c.stop_buffer_atr, c.min_stop_atr, c.max_stop_atr, c.trailing_atr) < 0.01:
            raise ValueError("stop ATR distances must be at least 0.01")
        if not c.min_stop_atr < c.max_stop_atr:
            raise ValueError("min_stop_atr must be less than max_stop_atr")
        if not 0.0 < c.risk_fraction <= 1.0:
            raise ValueError("risk_fraction must be in (0, 1]")
        if c.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if c.order_fraction > c.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not c.breakeven_trigger_r < c.trailing_trigger_r < c.take_profit_r:
            raise ValueError("Require breakeven_trigger_r < trailing_trigger_r < take_profit_r")

    def _validate_warmup(self) -> None:
        longest_window = max(
            self.config.rsi_period,
            self.config.ema_period,
            self.config.trend_ema_period,
            self.config.atr_period,
            self.config.drawdown_lookback,
            self.config.breakout_lookback,
        ) + self.config.confirm_window_bars
        required = self.signal_bar_type.spec.timedelta * longest_window
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(
                f"warmup_days provides {available}, but strategy requires at least {required}",
            )

    def _reset_runtime_state(self) -> None:
        self._rebound_state = ReboundState.SEEKING
        self._candidate_low: float | None = None
        self._candidate_atr: float | None = None
        self._candidate_ts: int | None = None
        self._candidate_kind: str | None = None
        self._candidate_age = 0
        self._entry_order_id = None
        self._entry_expected = 0.0
        self._entry_equity_basis = 0.0
        self._entry_atr = 0.0
        self._entry_stop = 0.0
        self._entry_qty = 0.0
        self._entry_value = 0.0
        self._entry_avg = 0.0
        self._exit_qty = 0.0
        self._exit_value = 0.0
        self._commission = 0.0
        self._initial_risk = 0.0
        self._active_stop = 0.0
        self._highest_close = 0.0
        self._hold_bars = 0
        self._ema_below_bars = 0
        self._exit_reason: str | None = None
        self._entry_abort_requested = False
        self._cooldown_remaining = 0
        self._loss_pause_remaining = 0
        self._consecutive_losses = 0
        self._warming_up = True
        self._has_started_trade = False
        self._legacy_state_checked = False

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
            self._process_signal_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._warming_up = False
        if not self._legacy_state_checked:
            self._legacy_state_checked = True
            if not self.portfolio.is_flat(self.config.instrument_id):
                self.log.error(f"Refusing to adopt an existing position: {self.config.instrument_id}")
                self.stop()
                return
            if self._has_pending_orders():
                self.log.error(f"Refusing to adopt existing orders: {self.config.instrument_id}")
                self.stop()
                return
        self._process_signal_bar(bar, allow_orders=True)

    def _process_signal_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        prior_high = max(self._drawdown_highs) if len(self._drawdown_highs) == self.config.drawdown_lookback else None
        breakout_high = max(self._breakout_highs) if len(self._breakout_highs) == self.config.breakout_lookback else None

        self._update_indicators(bar)
        if self._indicators_ready() and prior_high is not None and breakout_high is not None:
            if self._rebound_state == ReboundState.ENTRY_PENDING and self._entry_qty > 0.0 and allow_orders:
                if bar.low.as_double() <= self._entry_stop:
                    self._abort_entry("stop_during_partial_entry")
            elif self._rebound_state == ReboundState.LONG and allow_orders:
                self._manage_long(bar)
            elif self._rebound_state == ReboundState.EXIT_PENDING and allow_orders:
                self._retry_exit()
            elif self._rebound_state in {ReboundState.COOLDOWN, ReboundState.LOSS_PAUSE}:
                self._advance_pause_state()
            elif self._rebound_state in {ReboundState.SEEKING, ReboundState.ARMED}:
                self._process_setup(bar, prior_high, breakout_high, allow_orders=allow_orders)

        high = bar.high.as_double()
        self._drawdown_highs.append(high)
        self._breakout_highs.append(high)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        self.ema.update_raw(close)
        self.trend_ema.update_raw(close)
        self.atr.handle_bar(bar)

    def _indicators_ready(self) -> bool:
        return (
            self.rsi.initialized
            and self.ema.initialized
            and self.trend_ema.initialized
            and self.atr.initialized
            and self.atr.value > 0.0
        )

    def _process_setup(
        self,
        bar: Bar,
        prior_high: float,
        breakout_high: float,
        *,
        allow_orders: bool,
    ) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        tick = float(self.instrument.price_increment) if self.instrument is not None else 1e-12

        if self._rebound_state == ReboundState.SEEKING:
            kind = self._candidate_kind_for(high, low, close, prior_high, tick)
            if kind is not None:
                self._arm_candidate(bar, kind)
            return

        self._candidate_age += 1
        candidate_rsi = (
            self.config.trend_pullback_rsi
            if self._candidate_kind == "trend_pullback"
            else self.config.rsi_oversold
        )
        if low < float(self._candidate_low) and self._rsi_percent() <= candidate_rsi:
            self._arm_candidate(bar, self._candidate_kind or "deep_rebound")
            return
        if (
            self._candidate_age > self.config.confirm_window_bars
            or close < float(self._candidate_low) - self.config.invalidation_atr * float(self._candidate_atr)
        ):
            self._clear_candidate("expired_or_invalid")
            kind = self._candidate_kind_for(high, low, close, prior_high, tick)
            if kind is not None:
                self._arm_candidate(bar, kind)
            return

        trend_confirmed = (
            close >= self.trend_ema.value
            if self._candidate_kind == "trend_pullback"
            else close >= self.trend_ema.value * (1.0 - self.config.max_trend_discount_pct)
        )
        confirmed = (
            close > self.ema.value
            and trend_confirmed
            and close > breakout_high
            and self._rsi_percent() >= self.config.rsi_recovery
            and close - float(self._candidate_low) >= self.config.min_rebound_atr * float(self._candidate_atr)
            and close < prior_high
        )
        if not confirmed:
            return
        if not allow_orders:
            self._clear_candidate("historical_confirmation_consumed")
            return
        self._submit_entry(close)

    def _candidate_kind_for(
        self,
        high: float,
        low: float,
        close: float,
        prior_high: float,
        tick: float,
    ) -> str | None:
        return rebound_candidate_kind(
            rsi=self._rsi_percent(),
            drawdown=drawdown_from_high(prior_high, close),
            close_location=bar_close_location(high, low, close, tick),
            close=close,
            trend_ema=self.trend_ema.value,
            rsi_oversold=self.config.rsi_oversold,
            min_drawdown_pct=self.config.min_drawdown_pct,
            trend_pullback_rsi=self.config.trend_pullback_rsi,
            trend_pullback_drawdown_pct=self.config.trend_pullback_drawdown_pct,
            max_close_location=self.config.bottom_close_location,
        )

    def _arm_candidate(self, bar: Bar, kind: str) -> None:
        self._rebound_state = ReboundState.ARMED
        self._candidate_kind = kind
        self._candidate_low = bar.low.as_double()
        self._candidate_atr = self.atr.value
        self._candidate_ts = bar.ts_event
        self._candidate_age = 0
        self.log.info(
            f"ARMED kind={kind} low={self._candidate_low:.8f} rsi={self._rsi_percent():.2f} "
            f"atr={self._candidate_atr:.8f}",
        )

    def _rsi_percent(self) -> float:
        """Expose Nautilus RSI's 0-1 value on the conventional 0-100 scale."""
        return self.rsi.value * 100.0

    def _clear_candidate(self, reason: str) -> None:
        if self._rebound_state == ReboundState.ARMED:
            self.log.info(f"Candidate cleared: {reason}")
        self._rebound_state = ReboundState.SEEKING
        self._candidate_low = None
        self._candidate_atr = None
        self._candidate_ts = None
        self._candidate_kind = None
        self._candidate_age = 0

    def _submit_entry(self, expected_price: float) -> None:
        assert self.instrument is not None
        if self._has_pending_orders() or not self.portfolio.is_flat(self.config.instrument_id):
            return
        atr = self.atr.value
        stop = float(self._candidate_low) - self.config.stop_buffer_atr * atr
        unit_risk = expected_price - stop
        if not self.config.min_stop_atr * atr <= unit_risk <= self.config.max_stop_atr * atr:
            self._clear_candidate("stop_distance_out_of_range")
            return
        quantity = self._position_quantity(expected_price, unit_risk)
        if quantity is None:
            self._clear_candidate("quantity_unavailable")
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._reset_trade_tracking()
        self._entry_order_id = order.client_order_id
        self._entry_expected = expected_price
        self._entry_atr = atr
        self._entry_stop = stop
        self._active_stop = stop
        self._rebound_state = ReboundState.ENTRY_PENDING
        self._has_started_trade = True
        self.submit_order(order)
        self.log.info(
            f"ENTRY_PENDING expected={expected_price:.8f} stop={stop:.8f} qty={quantity}",
        )

    def _position_quantity(self, price: float, unit_risk: float | None = None):
        """Size the long from the managed budget; ATR risk only shrinks it.

        Uses the Runtime snapshot; never assumes flat equity or zero reservations.
        """
        c = self.config
        budget = c.initial_capital * c.leverage * c.order_fraction
        size_multiplier = 1.0
        if unit_risk is not None:
            if not math.isfinite(unit_risk) or unit_risk <= 0.0 or price <= 0.0:
                return None
            risk_notional = c.initial_capital * c.risk_fraction / unit_risk * price
            size_multiplier = min(1.0, risk_notional / budget)
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=size_multiplier,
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        # Post-fill notional cap: the managed budget (legacy equity x max_notional_fraction).
        self._entry_equity_basis = budget
        return quantity

    def _reset_trade_tracking(self) -> None:
        self._entry_qty = 0.0
        self._entry_value = 0.0
        self._entry_avg = 0.0
        self._exit_qty = 0.0
        self._exit_value = 0.0
        self._commission = 0.0
        self._initial_risk = 0.0
        self._highest_close = 0.0
        self._hold_bars = 0
        self._ema_below_bars = 0
        self._exit_reason = None
        self._entry_abort_requested = False

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        qty = event.last_qty.as_double()
        price = event.last_px.as_double()
        self._commission += event.commission.as_double()
        if event.order_side == OrderSide.BUY and event.client_order_id == self._entry_order_id:
            self._entry_qty += qty
            self._entry_value += qty * price
            self._entry_avg = self._entry_value / self._entry_qty
            if self._entry_risk_invalid():
                self._abort_entry("actual_entry_risk_invalid")
                return
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_open and not order.is_pending_cancel:
                self.cancel_order(order)
            elif order is not None and order.is_closed:
                self._activate_long()
        elif event.order_side == OrderSide.SELL and self._rebound_state == ReboundState.EXIT_PENDING:
            self._exit_qty += qty
            self._exit_value += qty * price

    def _entry_risk_invalid(self) -> bool:
        if self._entry_qty <= 0.0:
            return False
        adverse = max(0.0, self._entry_avg - self._entry_expected)
        actual_risk = self._entry_avg - self._entry_stop
        return (
            adverse > self.config.max_entry_slippage_atr * self._entry_atr
            or actual_risk > self.config.max_stop_atr * self._entry_atr
            or actual_risk <= 0.0
            or self._actual_notional_limit_exceeded()
        )

    def _actual_notional_limit_exceeded(self) -> bool:
        if self.instrument is None or self._entry_equity_basis <= 0.0:
            return False
        return notional_limit_exceeded(
            quantity=self._entry_qty,
            price=self._entry_avg,
            multiplier=float(self.instrument.multiplier),
            equity=self._entry_equity_basis,
            max_notional_fraction=1.0,
        )

    def _abort_entry(self, reason: str) -> None:
        self._entry_abort_requested = True
        self._exit_reason = reason
        if self._entry_order_id is not None:
            order = self.cache.order(self._entry_order_id)
            if order is not None and order.is_open and not order.is_pending_cancel:
                self.cancel_order(order)
                return
        if self._entry_qty > 0.0:
            self._activate_long()
            self._request_exit(reason)
        else:
            self._clear_candidate(reason)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        if event.client_order_id == self._entry_order_id:
            if self._entry_qty > 0.0:
                self._activate_long()
                if self._entry_abort_requested:
                    self._request_exit(self._exit_reason or "entry_aborted")
            else:
                self._clear_candidate("entry_canceled")

    def on_order_denied(self, event: OrderDenied) -> None:
        self._handle_order_failure(event.client_order_id, "denied")

    def on_order_rejected(self, event: OrderRejected) -> None:
        self._handle_order_failure(event.client_order_id, "rejected")

    def on_order_expired(self, event: OrderExpired) -> None:
        self._handle_order_failure(event.client_order_id, "expired")

    def on_order_cancel_rejected(self, event: OrderCancelRejected) -> None:
        if event.client_order_id == self._entry_order_id:
            self.log.warning(f"Entry cancel rejected: {event}")
        elif self._rebound_state == ReboundState.EXIT_PENDING:
            self.log.warning(f"Exit cancel rejected: {event}")

    def _handle_order_failure(self, client_order_id, reason: str) -> None:
        if client_order_id == self._entry_order_id:
            if self._entry_qty > 0.0:
                self._activate_long()
                if self._entry_abort_requested:
                    self._request_exit(self._exit_reason or reason)
            else:
                self._clear_candidate(f"entry_{reason}")
        elif self._rebound_state == ReboundState.EXIT_PENDING:
            self.log.warning(f"Exit order {reason}; will retry remaining position")

    def _activate_long(self) -> None:
        if self._entry_qty <= 0.0:
            return
        self._entry_avg = self._entry_value / self._entry_qty
        self._initial_risk = self._entry_avg - self._entry_stop
        if self._initial_risk <= 0.0:
            self._entry_abort_requested = True
        self._active_stop = self._entry_stop
        self._highest_close = self._entry_avg
        self._rebound_state = ReboundState.LONG
        self._clear_candidate_values()
        self.log.info(
            f"LONG avg={self._entry_avg:.8f} risk={self._initial_risk:.8f} qty={self._entry_qty:.8f}",
        )

    def _manage_long(self, bar: Bar) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._hold_bars += 1
        self._highest_close = max(self._highest_close, close)

        if low <= self._active_stop:
            self._request_exit("stop")
            return
        if close < self.ema.value:
            self._ema_below_bars += 1
        else:
            self._ema_below_bars = 0
        if self._ema_below_bars >= self.config.ema_exit_bars:
            self._request_exit("ema_failure")
            return
        if self._hold_bars >= self.config.max_hold_bars:
            self._request_exit("time_stop")
            return
        if high >= self._entry_avg + self.config.take_profit_r * self._initial_risk:
            self._request_exit("take_profit")
            return

        favorable_r = (high - self._entry_avg) / self._initial_risk
        next_stop = self._active_stop
        if favorable_r >= self.config.breakeven_trigger_r:
            next_stop = max(next_stop, self._entry_avg)
        if favorable_r >= self.config.trailing_trigger_r:
            next_stop = max(next_stop, self._highest_close - self.config.trailing_atr * self.atr.value)
        if next_stop > self._active_stop:
            self.log.info(f"Stop raised {self._active_stop:.8f} -> {next_stop:.8f}")
            self._active_stop = next_stop

    def _request_exit(self, reason: str) -> None:
        if self._rebound_state == ReboundState.EXIT_PENDING:
            return
        if self.portfolio.is_flat(self.config.instrument_id):
            return
        self._exit_reason = self._exit_reason or reason
        self._rebound_state = ReboundState.EXIT_PENDING
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.log.info(f"EXIT_PENDING reason={self._exit_reason}")

    def _retry_exit(self) -> None:
        if self.portfolio.is_flat(self.config.instrument_id):
            return
        if not self._has_pending_orders():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id == self.config.instrument_id and self._rebound_state == ReboundState.ENTRY_PENDING:
            order = self.cache.order(self._entry_order_id) if self._entry_order_id is not None else None
            if order is not None and order.is_closed:
                self._activate_long()

    def on_position_changed(self, event: PositionChanged) -> None:
        if event.instrument_id == self.config.instrument_id and self._rebound_state == ReboundState.EXIT_PENDING:
            self.log.info(f"Exit partially filled; remaining position {event.quantity}")

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id or not self._has_started_trade:
            return
        multiplier = float(self.instrument.multiplier) if self.instrument is not None else 1.0
        gross = self._exit_value * multiplier - self._entry_value * multiplier
        net = gross - self._commission
        self.log.info(
            f"CLOSED reason={self._exit_reason} gross={gross:.8f} commission={self._commission:.8f} net={net:.8f}",
        )
        if net < 0.0:
            self._consecutive_losses += 1
        else:
            self._consecutive_losses = 0
        if self._consecutive_losses >= self.config.max_consecutive_losses:
            self._rebound_state = ReboundState.LOSS_PAUSE
            self._loss_pause_remaining = self.config.loss_pause_bars - 1
        else:
            self._rebound_state = ReboundState.COOLDOWN
            self._cooldown_remaining = self.config.cooldown_bars - 1
        self._has_started_trade = False
        self._entry_order_id = None
        self._clear_candidate_values()

    def _advance_pause_state(self) -> None:
        if self._rebound_state == ReboundState.COOLDOWN:
            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1
                return
            self._rebound_state = ReboundState.SEEKING
        elif self._rebound_state == ReboundState.LOSS_PAUSE:
            if self._loss_pause_remaining > 0:
                self._loss_pause_remaining -= 1
                return
            self._rebound_state = ReboundState.SEEKING

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_candidate_values(self) -> None:
        self._candidate_low = None
        self._candidate_atr = None
        self._candidate_ts = None
        self._candidate_kind = None
        self._candidate_age = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.ema.reset()
        self.trend_ema.reset()
        self.atr.reset()
        self._drawdown_highs.clear()
        self._breakout_highs.clear()
        self._reset_runtime_state()
