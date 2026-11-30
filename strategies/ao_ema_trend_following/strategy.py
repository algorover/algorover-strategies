from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def entry_signal(
    *,
    open_price: float,
    close: float,
    previous_close: float,
    ema_fast: float,
    previous_ema_fast: float,
    ema_slow: float,
    ao: float,
    rsi: float,
    allow_long: bool,
    allow_short: bool,
) -> str | None:
    """Return the Pine entry direction for a completed bar."""
    crossed_above = previous_close <= previous_ema_fast and close > ema_fast
    crossed_below = previous_close >= previous_ema_fast and close < ema_fast
    if (
        allow_long
        and close > open_price
        and crossed_above
        and ema_fast > ema_slow
        and ao > 0.0
        and rsi > 50.0
    ):
        return "LONG"
    if (
        allow_short
        and close < open_price
        and crossed_below
        and ema_fast < ema_slow
        and ao < 0.0
        and rsi < 50.0
    ):
        return "SHORT"
    return None


def protective_levels(
    *,
    entry: float,
    is_long: bool,
    profit_pct: float,
    stop_pct: float,
) -> tuple[float, float]:
    """Return the source strategy's take-profit and stop prices."""
    profit_factor = 1.0 + profit_pct / 100.0
    stop_factor = 1.0 + stop_pct / 100.0
    if is_long:
        return entry * profit_factor, entry / stop_factor
    return entry / profit_factor, entry * stop_factor


def protective_exit(
    *,
    high: float,
    low: float,
    entry: float,
    is_long: bool,
    profit_pct: float,
    stop_pct: float,
) -> bool:
    """Return whether the completed bar touched either protective level."""
    if entry <= 0.0:
        return False
    target, stop = protective_levels(
        entry=entry,
        is_long=is_long,
        profit_pct=profit_pct,
        stop_pct=stop_pct,
    )
    if is_long:
        return high >= target or low <= stop
    return low <= target or high >= stop


class _SignalState:
    """Maintain the source EMA, AO, and Wilder RSI values incrementally."""

    def __init__(self, *, ao_fast: int, ao_slow: int, ema_fast: int, ema_slow: int, rsi: int):
        self.ao_fast = ao_fast
        self.ao_slow = ao_slow
        self.ema_fast_period = ema_fast
        self.ema_slow_period = ema_slow
        self.rsi_period = rsi
        self.midpoints: deque[float] = deque(maxlen=ao_slow)
        self.samples = 0
        self.ema_fast: float | None = None
        self.ema_slow: float | None = None
        self.previous_close: float | None = None
        self.previous_ema_fast: float | None = None
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self._seed_gains: deque[float] = deque(maxlen=rsi)
        self._seed_losses: deque[float] = deque(maxlen=rsi)
        self.ao: float | None = None
        self.rsi: float | None = None

    @staticmethod
    def _ema(value: float, previous: float | None, period: int) -> float:
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    def update(self, *, high: float, low: float, close: float) -> None:
        prior_close = self.previous_close
        self.previous_ema_fast = self.ema_fast
        self.ema_fast = self._ema(close, self.ema_fast, self.ema_fast_period)
        self.ema_slow = self._ema(close, self.ema_slow, self.ema_slow_period)
        self.midpoints.append((high + low) / 2.0)
        self.samples += 1
        if len(self.midpoints) >= self.ao_slow:
            values = list(self.midpoints)
            fast = sum(values[-self.ao_fast :]) / self.ao_fast
            slow = sum(values) / self.ao_slow
            self.ao = fast - slow

        if prior_close is not None:
            change = close - prior_close
            gain = max(change, 0.0)
            loss = max(-change, 0.0)
            if self.average_gain is None or self.average_loss is None:
                self._seed_gains.append(gain)
                self._seed_losses.append(loss)
                if len(self._seed_gains) == self.rsi_period:
                    self.average_gain = sum(self._seed_gains) / self.rsi_period
                    self.average_loss = sum(self._seed_losses) / self.rsi_period
            else:
                weight = self.rsi_period - 1
                self.average_gain = (self.average_gain * weight + gain) / self.rsi_period
                self.average_loss = (self.average_loss * weight + loss) / self.rsi_period
            if self.average_gain is not None and self.average_loss is not None:
                if self.average_loss == 0.0:
                    self.rsi = 100.0 if self.average_gain > 0.0 else 50.0
                else:
                    ratio = self.average_gain / self.average_loss
                    self.rsi = 100.0 - 100.0 / (1.0 + ratio)
        self.previous_close = close

    @property
    def ready(self) -> bool:
        return (
            self.samples >= self.ema_slow_period
            and self.previous_close is not None
            and self.previous_ema_fast is not None
            and self.ema_fast is not None
            and self.ema_slow is not None
            and self.ao is not None
            and self.rsi is not None
        )

    def reset(self) -> None:
        self.__init__(
            ao_fast=self.ao_fast,
            ao_slow=self.ao_slow,
            ema_fast=self.ema_fast_period,
            ema_slow=self.ema_slow_period,
            rsi=self.rsi_period,
        )


class AoEmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Awesome Oscillator and EMA trend-following configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    ao_fast_period: PositiveInt = 5
    ao_slow_period: PositiveInt = 34
    ema_fast_period: PositiveInt = 20
    ema_slow_period: PositiveInt = 200
    rsi_period: PositiveInt = 7
    profit_pct: PositiveFloat = 10.0
    stop_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 1


class AoEmaTrendFollowing(Strategy):
    """Trade one-minute AO and EMA trend confirmations from the FMZ source."""

    def __init__(self, config: AoEmaTrendFollowingConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = _SignalState(
            ao_fast=config.ao_fast_period,
            ao_slow=config.ao_slow_period,
            ema_fast=config.ema_fast_period,
            ema_slow=config.ema_slow_period,
            rsi=config.rsi_period,
        )
        self._entry_reference = 0.0

    def _validate_config(self) -> None:
        if self.config.ao_fast_period >= self.config.ao_slow_period:
            raise ValueError("ao_fast_period must be less than ao_slow_period")
        if self.config.ema_fast_period >= self.config.ema_slow_period:
            raise ValueError("ema_fast_period must be less than ema_slow_period")
        if not self.config.allow_long and not self.config.allow_short:
            raise ValueError("allow_long and allow_short must enable at least one side")
        required = self.config.bar_type.spec.timedelta * self.config.ema_slow_period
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
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        previous_close = self._state.previous_close
        previous_ema = self._state.ema_fast
        self._update_state(bar)
        if not self._state.ready or previous_close is None or previous_ema is None:
            return
        if self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            entry = self._entry_reference or self._average_entry_price()
            if protective_exit(
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                entry=entry,
                is_long=is_long,
                profit_pct=float(self.config.profit_pct),
                stop_pct=float(self.config.stop_pct),
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_reference = 0.0
                return

        direction = entry_signal(
            open_price=bar.open.as_double(),
            close=bar.close.as_double(),
            previous_close=previous_close,
            ema_fast=float(self._state.ema_fast),
            previous_ema_fast=previous_ema,
            ema_slow=float(self._state.ema_slow),
            ao=float(self._state.ao),
            rsi=float(self._state.rsi),
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        if direction == "LONG" and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double(), reverse=is_short)
        elif direction == "SHORT" and not is_short:
            self._enter(OrderSide.SELL, bar.close.as_double(), reverse=is_long)

    def _update_state(self, bar: Bar) -> None:
        self._state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry_price(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, reference: float, *, reverse: bool) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, reference)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=reference, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if reverse else 1.0)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=reference, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ao-ema-trend-following", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="ao-ema-trend-following", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_reference = reference
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._state.reset()
        self._entry_reference = 0.0
