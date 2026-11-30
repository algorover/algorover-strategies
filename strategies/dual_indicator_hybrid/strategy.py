from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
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

STRATEGY_SLUG = "dual-indicator-hybrid"


@dataclass(frozen=True)
class SignalDecision:
    """Describe the state transition and executable action for one closed bar."""

    condition: int
    action: str | None
    stop_price: float | None


def hybrid_trend_direction(
    *,
    open_price: float,
    close_price: float,
    fast_ema: float,
    medium_ema: float,
    trend_ma: float,
    atr: float,
    channel_range_length: float,
    strategy_type: str,
) -> int:
    """Return the source strategy's bullish, bearish, or neutral direction."""
    range_top = trend_ma + atr * channel_range_length
    range_bottom = trend_ma - atr * channel_range_length
    in_channel = (open_price <= range_top or close_price <= range_top) and (
        open_price >= range_bottom or close_price >= range_bottom
    )
    if in_channel:
        return 0

    fast_direction = 1 if fast_ema > medium_ema else -1
    trend_direction = 1 if close_price >= trend_ma else -1
    if strategy_type == "strategy_1":
        if trend_direction == 1 and fast_direction == 1 and trend_ma > medium_ema:
            return 0
        if trend_direction == -1 and fast_direction == -1 and trend_ma < medium_ema:
            return 0
    if trend_direction == 1 and fast_direction == 1:
        return 1
    if trend_direction == -1 and fast_direction == -1:
        return -1
    return 0


def advance_condition(
    *,
    previous_condition: int,
    trend_direction: int,
    fast_ema: float,
    medium_ema: float,
    position_type: str,
    stop_loss_enabled: bool,
    stop_loss_pct: float,
    stop_price: float | None,
    open_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
) -> SignalDecision:
    """Apply the Pine condition precedence and return the bar-close action.

    The condition can flip while the opposite position is still open. In that
    case the source closes the position without entering the new side, and the
    latched condition prevents a delayed entry on the following bar.
    """
    fast_direction = 1 if fast_ema > medium_ema else -1
    entry_long = trend_direction == 1 and position_type != "only_short"
    entry_short = trend_direction == -1 and position_type != "only_long"
    exit_long = (
        (trend_direction != 1 or fast_direction == -1)
        and previous_condition == 1
        and position_type != "only_short"
    )
    exit_short = (
        (trend_direction != -1 or fast_direction == 1)
        and previous_condition == -1
        and position_type != "only_long"
    )

    stop_hit = False
    if stop_loss_enabled and stop_price is not None and previous_condition != 0:
        stop_hit = low_price <= stop_price <= high_price
        if previous_condition == 1 and close_price < stop_price:
            stop_hit = True
        if previous_condition == -1 and close_price > stop_price:
            stop_hit = True

    next_condition = previous_condition
    next_stop = stop_price
    if previous_condition != 1 and entry_long:
        next_condition = 1
        next_stop = close_price * (1.0 - stop_loss_pct / 100.0)
    elif previous_condition != -1 and entry_short:
        next_condition = -1
        next_stop = close_price * (1.0 + stop_loss_pct / 100.0)
    elif previous_condition != 0 and stop_hit:
        next_condition = 0
        next_stop = None
    elif previous_condition != 0 and (exit_long or exit_short):
        next_condition = 0
        next_stop = None

    entered_long = previous_condition != 1 and next_condition == 1
    entered_short = previous_condition != -1 and next_condition == -1
    closed_long = previous_condition == 1 and exit_long and not stop_hit
    closed_short = previous_condition == -1 and exit_short and not stop_hit
    if stop_hit and previous_condition != 0:
        action = "exit"
    elif closed_long or closed_short:
        action = "exit"
    elif entered_long:
        action = "enter_long"
    elif entered_short:
        action = "enter_short"
    else:
        action = None
    return SignalDecision(next_condition, action, next_stop)


class _Ema:
    """Pine-compatible EMA seeded with a simple average."""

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


class _Sma:
    """Fixed-window simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period

    def reset(self) -> None:
        self._values.clear()


class _Atr:
    """Wilder ATR with the same simple-average seed used by Pine RMA."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self._previous_close = None
        self.value = None


class DualIndicatorHybridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the EMA and trend-channel hybrid strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 26
    medium_ema_period: PositiveInt = 50
    trend_ma_period: PositiveInt = 200
    trend_ma_type: str = "sma"
    channel_range_length: PositiveFloat = 0.618
    stop_loss_enabled: bool = False
    stop_loss_pct: PositiveFloat = 2.618
    position_type: str = "both"
    strategy_type: str = "strategy_2"
    warmup_days: PositiveInt = 9
    loss_exit_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualIndicatorHybrid(Strategy):
    """Trade when EMA direction agrees with a lagged trend channel.

    Signals use completed one-hour bars. The trend average is deliberately
    lagged by one bar to reproduce the non-repainting Pine security request.

    Strategy Refactor V3 (2026-09-25): every opening order is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current equity, gross
    position and reserved opening orders). The added ``loss_exit_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. It is independent of the optional source ``stop_loss_pct``.
    """

    def __init__(self, config: DualIndicatorHybridConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self._fast = _Ema(config.fast_ema_period)
        self._medium = _Ema(config.medium_ema_period)
        self._trend = _Sma(config.trend_ma_period) if config.trend_ma_type == "sma" else _Ema(config.trend_ma_period)
        self._atr = _Atr(config.trend_ma_period)
        self._previous_trend: float | None = None
        self._condition = 0
        self._stop_price: float | None = None
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.medium_ema_period:
            raise ValueError("fast_ema_period must be less than medium_ema_period")
        if self.config.trend_ma_type not in {"sma", "ema"}:
            raise ValueError("trend_ma_type must be sma or ema")
        if self.config.position_type not in {"both", "only_long", "only_short"}:
            raise ValueError("position_type must be both, only_long, or only_short")
        if self.config.strategy_type not in {"strategy_1", "strategy_2"}:
            raise ValueError("strategy_type must be strategy_1 or strategy_2")
        if not 0.1 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.loss_exit_pct < 100.0:
            raise ValueError("loss_exit_pct must be at least 0.1 and below 100")
        required = self.config.bar_type.spec.timedelta * (self.config.trend_ma_period + 1)
        if timedelta(days=self.config.warmup_days) < required:
            raise ValueError("warmup_days does not cover the indicator initialization")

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
            self._process_bar(data, execute=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, execute=True)

    def _process_bar(self, bar: Bar, *, execute: bool) -> None:
        open_price = bar.open.as_double()
        high_price = bar.high.as_double()
        low_price = bar.low.as_double()
        close_price = bar.close.as_double()
        fast = self._fast.update(close_price)
        medium = self._medium.update(close_price)
        atr = self._atr.update(high_price, low_price, close_price)
        current_trend = self._trend.update(close_price)
        lagged_trend = self._previous_trend
        self._previous_trend = current_trend
        if fast is None or medium is None or atr is None or lagged_trend is None:
            return

        direction = hybrid_trend_direction(
            open_price=open_price,
            close_price=close_price,
            fast_ema=fast,
            medium_ema=medium,
            trend_ma=lagged_trend,
            atr=atr,
            channel_range_length=float(self.config.channel_range_length),
            strategy_type=self.config.strategy_type,
        )
        decision = advance_condition(
            previous_condition=self._condition,
            trend_direction=direction,
            fast_ema=fast,
            medium_ema=medium,
            position_type=self.config.position_type,
            stop_loss_enabled=self.config.stop_loss_enabled,
            stop_loss_pct=float(self.config.stop_loss_pct),
            stop_price=self._stop_price,
            open_price=open_price,
            high_price=high_price,
            low_price=low_price,
            close_price=close_price,
        )
        self._condition = decision.condition
        self._stop_price = decision.stop_price
        if not execute:
            return
        if self._risk_exit_active(bar) or self._has_pending_orders():
            return
        self._execute(decision.action, close_price)

    def _execute(self, action: str | None, close_price: float) -> None:
        """Signal exits close reduce-only; entries open only while flat (never a netting flip)."""
        if action == "exit":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "enter_long" and self.portfolio.is_flat(self.config.instrument_id):
            self._enter(OrderSide.BUY, close_price)
        elif action == "enter_short" and self.portfolio.is_flat(self.config.instrument_id):
            self._enter(OrderSide.SELL, close_price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assumes flat."""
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

    def _risk_exit_active(self, bar: Bar) -> bool:
        """Apply the loss exit and the persistent exit latch; True while exiting."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if not self._exit_pending:
            return False
        return self._latch_exit(in_position)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Completed-bar loss check against the actual average fill (scaled by 100)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.loss_exit_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._exit_pending = False
        self._fast.reset()
        self._medium.reset()
        self._trend.reset()
        self._atr.reset()
        self._previous_trend = None
        self._condition = 0
        self._stop_price = None
