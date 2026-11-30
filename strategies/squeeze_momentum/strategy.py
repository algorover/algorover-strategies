"""Squeeze momentum domain helpers and NautilusTrader adapter."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import sqrt
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "squeeze-momentum"


def risk_size_multiplier(
    *,
    price: float,
    atr: float,
    risk_fraction: float,
    atr_multiple: float,
) -> float:
    """Return the source ATR-risk notional as a fraction of the one-times cap, bounded at 1.

    The source sized ``min(equity * risk_fraction / (atr * atr_multiple), equity / price)``;
    as a notional fraction of the one-times budget that is
    ``min(1, risk_fraction * price / (atr * atr_multiple))``.
    """

    inputs = (price, atr, risk_fraction, atr_multiple)
    if any(not isfinite(value) or value <= 0.0 for value in inputs):
        raise ValueError("position sizing inputs must be finite and positive")
    return min(1.0, risk_fraction * price / (atr * atr_multiple))


def next_trailing_stop(
    *,
    direction: Literal["LONG", "SHORT"],
    previous: float,
    favorable_price: float,
    atr: float,
    atr_multiple: float,
) -> float:
    """Return the next ATR stop without moving it in an adverse direction."""

    if direction not in ("LONG", "SHORT"):
        raise ValueError("direction must be LONG or SHORT")
    if any(not isfinite(value) for value in (previous, favorable_price, atr, atr_multiple)):
        raise ValueError("trailing stop inputs must be finite")
    if atr <= 0.0 or atr_multiple <= 0.0:
        raise ValueError("atr and atr_multiple must be positive")
    offset = atr * atr_multiple
    candidate = favorable_price - offset if direction == "LONG" else favorable_price + offset
    return max(previous, candidate) if direction == "LONG" else min(previous, candidate)


def linear_regression_last(values: list[float]) -> float:
    """Return the fitted OLS value at the final index of a finite series."""

    if len(values) < 2 or any(not isfinite(value) for value in values):
        raise ValueError("values must contain at least two finite numbers")

    count = len(values)
    mean_x = (count - 1) / 2.0
    offset = values[0]
    deviations = [value - offset for value in values]
    if any(not isfinite(value) for value in deviations):
        raise ValueError("values are too far apart for finite regression")
    mean_deviation = sum(deviations) / count
    covariance = sum(
        (index - mean_x) * (deviation - mean_deviation)
        for index, deviation in enumerate(deviations)
    )
    variance = sum((index - mean_x) ** 2 for index in range(count))
    slope = covariance / variance
    fitted_deviation = mean_deviation + slope * ((count - 1) - mean_x)
    result = offset + fitted_deviation
    if not isfinite(result):
        raise ValueError("linear regression result must be finite")
    return result


def signal_direction(
    *,
    released: bool,
    current_momentum: float,
    previous_momentum: float,
    close: float,
    ema: float,
    allow_long: bool,
    allow_short: bool,
) -> Literal["LONG", "SHORT"] | None:
    """Return the enabled direction confirmed by release, momentum, and EMA."""

    if not released:
        return None
    if allow_long and current_momentum > 0.0 and current_momentum > previous_momentum and close > ema:
        return "LONG"
    if allow_short and current_momentum < 0.0 and current_momentum < previous_momentum and close < ema:
        return "SHORT"
    return None


def squeeze_on(*, bb_lower: float, bb_upper: float, kc_lower: float, kc_upper: float) -> bool:
    """Return whether both Bollinger Bands lie strictly inside the Keltner Channel."""

    return bb_lower > kc_lower and bb_upper < kc_upper


def squeeze_released(*, previous: bool, current: bool) -> bool:
    """Return whether squeeze state changed from active to inactive."""

    return previous and not current


def trade_action(
    *,
    position: Literal["FLAT", "LONG", "SHORT"],
    pending_orders: bool,
    close: float,
    bar_high: float,
    bar_low: float,
    stop_price: float | None,
    momentum: float,
    entry_direction: Literal["LONG", "SHORT"] | None,
) -> Literal["BUY", "SELL", "EXIT"] | None:
    """Map completed-bar state to the single order action it permits."""

    if position == "LONG":
        if (stop_price is not None and bar_low <= stop_price) or momentum <= 0.0:
            return "EXIT"
        return None
    if position == "SHORT":
        if (stop_price is not None and bar_high >= stop_price) or momentum >= 0.0:
            return "EXIT"
        return None
    if position != "FLAT":
        raise ValueError("position must be FLAT, LONG, or SHORT")
    if pending_orders:
        return None
    if entry_direction == "LONG":
        return "BUY"
    if entry_direction == "SHORT":
        return "SELL"
    return None


class SqueezeMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for hourly squeeze-release momentum trading."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    bollinger_period: PositiveInt = 20
    bollinger_k: PositiveFloat = 2.0
    keltner_period: PositiveInt = 20
    keltner_k: PositiveFloat = 1.5
    momentum_period: PositiveInt = 20
    trend_ema_period: PositiveInt = 100
    atr_period: PositiveInt = 14
    atr_multiple: PositiveFloat = 2.0
    risk_fraction: PositiveFloat = 0.01
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 6
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SqueezeMomentumState:
    """Bounded completed-bar state with dependency-free indicator calculations.

    EMAs use the standard recursive ``2 / (period + 1)`` update seeded by the
    first close. ATR is a simple moving average of true range.
    """

    def __init__(
        self,
        *,
        bollinger_period: int,
        bollinger_k: float,
        keltner_period: int,
        keltner_k: float,
        momentum_period: int,
        trend_ema_period: int,
        atr_period: int,
    ) -> None:
        self.bollinger_period = bollinger_period
        self.bollinger_k = bollinger_k
        self.keltner_period = keltner_period
        self.keltner_k = keltner_k
        self.momentum_period = momentum_period
        self.trend_ema_period = trend_ema_period
        self.atr_period = atr_period
        window = max(bollinger_period, keltner_period, momentum_period)
        self.opens: deque[float] = deque(maxlen=window)
        self.closes: deque[float] = deque(maxlen=window)
        self.highs: deque[float] = deque(maxlen=momentum_period)
        self.lows: deque[float] = deque(maxlen=momentum_period)
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.deviations: deque[float] = deque(maxlen=momentum_period)
        self.trend_ema = 0.0
        self.keltner_ema = 0.0
        self.momentum_ema = 0.0
        self.atr = 0.0
        self.momentum = 0.0
        self.previous_momentum: float | None = None
        self.squeeze: bool | None = None
        self.released = False
        self._previous_close: float | None = None
        self._last_bar_key: object | None = None
        self._updates = 0
        self._has_momentum = False

    @staticmethod
    def _ema(previous: float, value: float, period: int, *, first: bool) -> float:
        if first:
            return value
        alpha = 2.0 / (period + 1.0)
        return previous + alpha * (value - previous)

    @property
    def ready(self) -> bool:
        return (
            len(self.closes) >= max(self.bollinger_period, self.keltner_period)
            and len(self.true_ranges) >= self.atr_period
            and len(self.deviations) >= self.momentum_period
            and self._updates >= self.trend_ema_period
        )

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        bar_key: object,
    ) -> bool:
        """Update once for a unique completed signal bar; return whether accepted."""

        if bar_key == self._last_bar_key:
            return False
        if not all(isfinite(value) for value in (open_price, high, low, close)) or low > high:
            raise ValueError("bar prices must be finite and high must be at least low")

        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        self.true_ranges.append(true_range)
        self.opens.append(open_price)
        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)
        first = self._updates == 0
        self.trend_ema = self._ema(
            self.trend_ema,
            close,
            self.trend_ema_period,
            first=first,
        )
        self.keltner_ema = self._ema(
            self.keltner_ema,
            close,
            self.keltner_period,
            first=first,
        )
        self.momentum_ema = self._ema(
            self.momentum_ema,
            close,
            self.momentum_period,
            first=first,
        )
        self.atr = sum(self.true_ranges) / len(self.true_ranges)
        self._updates += 1
        self._previous_close = close
        self._last_bar_key = bar_key

        if len(self.highs) >= self.momentum_period:
            range_midpoint = (max(self.highs) + min(self.lows)) / 2.0
            basis = (range_midpoint + self.momentum_ema) / 2.0
            self.deviations.append(close - basis)
        if len(self.deviations) >= self.momentum_period:
            self.previous_momentum = self.momentum if self._has_momentum else None
            self.momentum = linear_regression_last(list(self.deviations))
            self._has_momentum = True

        if len(self.closes) >= self.bollinger_period and len(self.true_ranges) >= self.atr_period:
            bb_values = list(self.closes)[-self.bollinger_period :]
            bb_middle = sum(bb_values) / self.bollinger_period
            variance = sum((value - bb_middle) ** 2 for value in bb_values) / self.bollinger_period
            deviation = sqrt(variance)
            current_squeeze = squeeze_on(
                bb_lower=bb_middle - self.bollinger_k * deviation,
                bb_upper=bb_middle + self.bollinger_k * deviation,
                kc_lower=self.keltner_ema - self.keltner_k * self.atr,
                kc_upper=self.keltner_ema + self.keltner_k * self.atr,
            )
            self.released = self.squeeze is True and not current_squeeze
            self.squeeze = current_squeeze
        else:
            self.released = False
        return True

    def entry_direction(self, *, close: float, allow_long: bool, allow_short: bool):
        if not self.ready or self.previous_momentum is None:
            return None
        return signal_direction(
            released=self.released,
            current_momentum=self.momentum,
            previous_momentum=self.previous_momentum,
            close=close,
            ema=self.trend_ema,
            allow_long=allow_long,
            allow_short=allow_short,
        )

    def reset(self) -> None:
        self.__init__(
            bollinger_period=self.bollinger_period,
            bollinger_k=self.bollinger_k,
            keltner_period=self.keltner_period,
            keltner_k=self.keltner_k,
            momentum_period=self.momentum_period,
            trend_ema_period=self.trend_ema_period,
            atr_period=self.atr_period,
        )


class SqueezeMomentum(Strategy):
    """Trade squeeze releases on completed signal bars with ATR risk control.

    Strategy Refactor V3 (2026-09-26): entries go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source sized
    ``min(equity x risk_fraction / (ATR x atr_multiple), equity / price)`` from the account
    balance; that is now ``initial_capital x leverage x order_fraction`` (1.0, the source
    one-times cap) times the bounded ``strategy_size_multiplier``
    ``min(1, risk_fraction x price / (ATR x atr_multiple))``. The ATR trailing stop and
    momentum exits are unchanged; after a restart without in-memory stop state the stop is
    rebuilt from the actual average fill (``avg_px_open``) and the current ATR, and a
    position without a strategy position record is closed reduce-only.
    """

    def __init__(self, config: SqueezeMomentumConfig) -> None:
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
        required = self.signal_bar_type.spec.timedelta * config.trend_ema_period
        if timedelta(days=config.warmup_days) < required:
            raise ValueError(f"warmup_days must cover at least {required}")
        self._indicator_state = SqueezeMomentumState(
            bollinger_period=config.bollinger_period,
            bollinger_k=config.bollinger_k,
            keltner_period=config.keltner_period,
            keltner_k=config.keltner_k,
            momentum_period=config.momentum_period,
            trend_ema_period=config.trend_ema_period,
            atr_period=config.atr_period,
        )
        self._stop_price: float | None = None
        self._entry_order_id = None
        self._entry_side: OrderSide | None = None
        self._entry_atr = 0.0
        self._entry_fill_qty = 0.0
        self._entry_fill_value = 0.0
        self._entry_avg_fill = 0.0
        self._entry_equity_basis = 0.0
        self._exit_pending = False

    def _validate_config(self) -> None:
        positive_fields = (
            "bollinger_period",
            "bollinger_k",
            "keltner_period",
            "keltner_k",
            "momentum_period",
            "trend_ema_period",
            "atr_period",
            "atr_multiple",
            "risk_fraction",
            "warmup_days",
        )
        for field in positive_fields:
            value = getattr(self.config, field)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be positive")
        if self.config.risk_fraction > 1.0:
            raise ValueError("risk_fraction must be at most 1")
        if self.config.atr_multiple < 0.1:
            raise ValueError("atr_multiple must be at least 0.1")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not self.config.allow_long and not self.config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be disabled")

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
        callback_bar_types = (self.signal_bar_type, self.composite_bar_type)
        if isinstance(data, Bar) and data.bar_type in callback_bar_types:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        callback_bar_types = (self.signal_bar_type, self.composite_bar_type)
        if bar.bar_type not in callback_bar_types or self.instrument is None:
            return
        if not self._update_state(bar) or not self._indicator_state.ready:
            return

        pending = bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )
        close = bar.close.as_double()
        if self.portfolio.is_net_long(self.config.instrument_id):
            position = "LONG"
        elif self.portfolio.is_net_short(self.config.instrument_id):
            position = "SHORT"
        else:
            position = "FLAT"
        retry_interrupted_exit = SqueezeMomentum._refresh_exit_state(
            self,
            position=position,
            pending_orders=pending,
        )
        if position != "FLAT" and self._stop_price is None:
            # Restart without in-memory stop state: rebuild from the actual average fill.
            entry = SqueezeMomentum._entry_price(self)
            if entry is None:
                # No strategy position record: exit rather than hold unprotected.
                retry_interrupted_exit = True
            else:
                offset = self._indicator_state.atr * self.config.atr_multiple
                self._stop_price = entry - offset if position == "LONG" else entry + offset

        direction = self._indicator_state.entry_direction(
            close=close,
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        action = trade_action(
            position=position,
            pending_orders=pending,
            close=close,
            bar_high=bar.high.as_double(),
            bar_low=bar.low.as_double(),
            stop_price=self._stop_price,
            momentum=self._indicator_state.momentum,
            entry_direction=direction,
        )
        if retry_interrupted_exit:
            action = "EXIT"
        if action == "EXIT":
            partial_entry_pending = bool(
                pending
                and getattr(self, "_entry_order_id", None) is not None
                and getattr(self, "_entry_fill_qty", 0.0) > 0.0
            )
            SqueezeMomentum._request_exit(
                self,
                cancel_entry_remainder=partial_entry_pending,
            )
        elif action == "BUY":
            self._enter(OrderSide.BUY, close)
        elif action == "SELL":
            self._enter(OrderSide.SELL, close)
        elif position == "LONG" and self._stop_price is not None:
            self._stop_price = next_trailing_stop(
                direction="LONG",
                previous=self._stop_price,
                favorable_price=bar.high.as_double(),
                atr=self._indicator_state.atr,
                atr_multiple=self.config.atr_multiple,
            )
        elif position == "SHORT" and self._stop_price is not None:
            self._stop_price = next_trailing_stop(
                direction="SHORT",
                previous=self._stop_price,
                favorable_price=bar.low.as_double(),
                atr=self._indicator_state.atr,
                atr_multiple=self.config.atr_multiple,
            )

    def _update_state(self, bar: Bar) -> bool:
        return self._indicator_state.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            bar_key=bar.ts_event,
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        try:
            size_multiplier = risk_size_multiplier(
                price=price, atr=self._indicator_state.atr,
                risk_fraction=self.config.risk_fraction, atr_multiple=self.config.atr_multiple,
            )
        except ValueError:
            self.log.warning("ATR risk sizing inputs are not positive; entry skipped")
            return
        quantity = self._position_quantity(price, size_multiplier)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self._entry_side = side
        self._entry_atr = self._indicator_state.atr
        self._entry_fill_qty = 0.0
        self._entry_fill_value = 0.0
        self._entry_avg_fill = 0.0
        self._stop_price = None
        self._exit_pending = False
        self.submit_order(order)

    def _request_exit(self, *, cancel_entry_remainder: bool, force: bool = False) -> None:
        if getattr(self, "_exit_pending", False) and not force:
            return
        if cancel_entry_remainder:
            self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._exit_pending = True

    def _refresh_exit_state(self, *, position: str, pending_orders: bool) -> bool:
        if position == "FLAT":
            if not pending_orders:
                SqueezeMomentum._clear_trade_tracking(self)
            return False
        if getattr(self, "_exit_pending", False) and not pending_orders:
            self._exit_pending = False
            return True
        return False

    def _clear_trade_tracking(self) -> None:
        self._stop_price = None
        self._entry_order_id = None
        self._entry_side = None
        self._entry_atr = 0.0
        self._entry_fill_qty = 0.0
        self._entry_fill_value = 0.0
        self._entry_avg_fill = 0.0
        self._entry_equity_basis = 0.0
        self._exit_pending = False

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if event.client_order_id != self._entry_order_id or event.order_side != self._entry_side:
            return
        exit_was_pending = self._exit_pending
        quantity = event.last_qty.as_double()
        fill_price = event.last_px.as_double()
        if quantity <= 0.0 or fill_price <= 0.0:
            return
        self._entry_fill_qty += quantity
        self._entry_fill_value += quantity * fill_price
        self._entry_avg_fill = self._entry_fill_value / self._entry_fill_qty
        offset = self._entry_atr * self.config.atr_multiple
        if self._entry_side == OrderSide.BUY:
            self._stop_price = self._entry_avg_fill - offset
        else:
            self._stop_price = self._entry_avg_fill + offset

        assert self.instrument is not None
        actual_notional = (
            self._entry_fill_qty
            * self._entry_avg_fill
            * float(self.instrument.multiplier)
        )
        notional_exceeded = (
            self._entry_equity_basis > 0.0
            and actual_notional > self._entry_equity_basis
        )
        if notional_exceeded:
            self.log.error(
                f"Actual entry notional exceeds the exposure cap: {actual_notional} > "
                f"{self._entry_equity_basis}",
            )
        if exit_was_pending or notional_exceeded:
            SqueezeMomentum._request_exit(
                self,
                cancel_entry_remainder=True,
                force=exit_was_pending,
            )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _position_quantity(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
        # The fill check compares actual entry notional with the V3 exposure cap.
        self._entry_equity_basis = decision.maximum_notional
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self._indicator_state.reset()
        self.instrument = None
        SqueezeMomentum._clear_trade_tracking(self)
