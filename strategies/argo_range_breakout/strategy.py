from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class ArgoSignal:
    """Return the source entry direction and current channel limits."""

    side: str | None
    close_long: bool
    close_short: bool
    upper_limit: float
    lower_limit: float


class ArgoChannel:
    """Evaluate Pine rolling channels and cross functions on completed bars."""

    def __init__(
        self,
        length: int = 47,
        deviation: float = 2.0,
        past_bars: int = 5,
        tolerance: float = 1000.0,
    ) -> None:
        if length < 1:
            raise ValueError("length must be positive")
        if past_bars < 1:
            raise ValueError("past_bars must be positive")
        if tolerance <= deviation:
            raise ValueError("tolerance must exceed deviation")
        self.length = length
        self.deviation = deviation
        self.past_bars = past_bars
        self.tolerance = tolerance
        self._highs: deque[float] = deque(maxlen=length + past_bars + 2)
        self._lows: deque[float] = deque(maxlen=length + past_bars + 2)
        self._closes: deque[float] = deque(maxlen=length + past_bars + 2)

    def update(self, high: float, low: float, close: float) -> ArgoSignal | None:
        """Append one bar and return source signals after Pine warm-up."""
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        required = max(self.length + 1, self.past_bars + 2)
        if len(self._closes) < required:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        closes = list(self._closes)
        upper = max(highs[-self.length :])
        prior_upper = max(highs[-self.length - 1 : -1])
        lower = min(lows[-self.length :])
        prior_lower = min(lows[-self.length - 1 : -1])
        factor = 1.0 - self.deviation / self.tolerance
        upper_limit = upper * factor
        prior_upper_limit = prior_upper * factor
        lower_limit = lower / factor
        prior_lower_limit = prior_lower / factor

        buy = _cross_over(closes[-1], upper_limit, closes[-2], prior_upper_limit)
        sell = _cross_under(closes[-1], lower_limit, closes[-2], prior_lower_limit)
        past_high = highs[-self.past_bars - 1]
        prior_past_high = highs[-self.past_bars - 2]
        past_low = lows[-self.past_bars - 1]
        prior_past_low = lows[-self.past_bars - 2]
        close_long = _cross(past_high, upper, prior_past_high, prior_upper)
        close_short = _cross(past_low, lower, prior_past_low, prior_lower)
        side = "BUY" if buy else "SELL" if sell else None
        return ArgoSignal(side, close_long, close_short, upper_limit, lower_limit)

    def reset(self) -> None:
        """Clear all rolling source values."""
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()


def _cross_over(current_a: float, current_b: float, prior_a: float, prior_b: float) -> bool:
    return current_a > current_b and prior_a <= prior_b


def _cross_under(current_a: float, current_b: float, prior_a: float, prior_b: float) -> bool:
    return current_a < current_b and prior_a >= prior_b


def _cross(current_a: float, current_b: float, prior_a: float, prior_b: float) -> bool:
    return _cross_over(current_a, current_b, prior_a, prior_b) or _cross_under(
        current_a,
        current_b,
        prior_a,
        prior_b,
    )


def protective_exit(
    side: str,
    entry_price: float,
    favorable_price: float,
    high: float,
    low: float,
    tick_size: float,
    *,
    target_input: int = 0,
    stop_input: int = 90,
    trailing_input: int = 40,
) -> tuple[bool, float]:
    """Return the protective exit decision and updated favorable extreme."""
    target_distance = target_input * 10 * tick_size
    stop_distance = stop_input * 10 * tick_size
    trailing_distance = trailing_input * 10 * tick_size
    if side == "LONG":
        favorable_price = max(favorable_price, high)
        hit_target = target_input > 0 and high >= entry_price + target_distance
        hit_stop = stop_input > 0 and low <= entry_price - stop_distance
        hit_trailing = trailing_input > 0 and low <= favorable_price - trailing_distance
    elif side == "SHORT":
        favorable_price = min(favorable_price, low)
        hit_target = target_input > 0 and low <= entry_price - target_distance
        hit_stop = stop_input > 0 and high >= entry_price + stop_distance
        hit_trailing = trailing_input > 0 and high >= favorable_price + trailing_distance
    else:
        raise ValueError("side must be LONG or SHORT")
    return hit_target or hit_stop or hit_trailing, favorable_price


class ArgoRangeBreakoutConfig(ManagedStrategyConfig, frozen=True):
    """FMZ 428623 configuration with all numeric source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    risk: float = 1.0
    length: PositiveInt = 47
    stop_bound: int = 10
    stop_plot: PositiveInt = 5
    deviation: PositiveFloat = 2.0
    past_bars: PositiveInt = 5
    target_input: int = 0
    stop_input: PositiveInt = 90
    trailing_input: PositiveInt = 40
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 11
    trade_start_ns: PositiveInt = 1


class ArgoRangeBreakout(Strategy):
    """Preserve ARGO channel signals, lifecycle exits, and tick-based protection."""

    def __init__(self, config: ArgoRangeBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.channel = ArgoChannel(
            length=config.length,
            deviation=float(config.deviation),
            past_bars=config.past_bars,
        )
        self._entry_price: float | None = None
        self._favorable_price: float | None = None
        self._tracked_side: str | None = None
        self._hold_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signal = self.channel.update(high, low, close)
        if not allow_orders or signal is None:
            return
        position_side = self._position_side()
        if position_side is None:
            self._clear_protection()
        elif self._tracked_side != position_side or self._entry_price is None:
            self._entry_price = close
            self._favorable_price = close
            self._tracked_side = position_side
            self._hold_bars = 0
        else:
            self._hold_bars += 1
            if self._hold_bars >= int(self.config.max_hold_bars):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_protection()
                return

        if position_side is not None and self._protective_exit(position_side, high, low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        desired_side = None
        if signal.side is not None:
            desired_side = "LONG" if signal.side == "BUY" else "SHORT"
        if (
            position_side is not None
            and desired_side is not None
            and position_side != desired_side
            and not self._has_pending_orders()
        ):
            self._submit_entry(signal.side, price=close, reversing=True)
            self._entry_price = close
            self._favorable_price = close
            self._tracked_side = desired_side
            self._hold_bars = 0
            return
        if position_side == "LONG" and signal.close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if position_side == "SHORT" and signal.close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal.side is None or self._has_pending_orders():
            return
        if position_side == desired_side:
            return
        self._submit_entry(signal.side, price=close, reversing=False)
        self._entry_price = close
        self._favorable_price = close
        self._tracked_side = desired_side
        self._hold_bars = 0

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _protective_exit(self, side: str, high: float, low: float) -> bool:
        assert self.instrument is not None
        assert self._entry_price is not None
        assert self._favorable_price is not None
        should_exit, self._favorable_price = protective_exit(
            side,
            self._entry_price,
            self._favorable_price,
            high,
            low,
            self.instrument.price_increment.as_double(),
            target_input=self.config.target_input,
            stop_input=self.config.stop_input,
            trailing_input=self.config.trailing_input,
        )
        return should_exit

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, signal_side: str, *, price: float, reversing: bool) -> None:
        """Submit the triggered Pine stop entry as an immediately marketable order."""
        assert self.instrument is not None
        multiplier = 2.0 if reversing else 1.0
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=multiplier,
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="argo-range-breakout", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="argo-range-breakout", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional,
                     "quantity": quantity.as_double(), "strategy_size_multiplier": multiplier},
        )
        side = OrderSide.BUY if signal_side == "BUY" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _clear_protection(self) -> None:
        self._entry_price = None
        self._favorable_price = None
        self._tracked_side = None
        self._hold_bars = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.channel.reset()
        self._clear_protection()
