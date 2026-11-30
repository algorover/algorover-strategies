"""FMZ squeeze-momentum signal logic and its NautilusTrader adapter."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


Direction = Literal["LONG", "SHORT"]
STRATEGY_SLUG = "dual-moving-average-momentum-squeeze-strategy"


def linear_regression_last(values: list[float]) -> float:
    """Return the ordinary least-squares fitted value at the final index."""

    if len(values) < 2 or any(not isfinite(value) for value in values):
        raise ValueError("values must contain at least two finite numbers")
    count = len(values)
    mean_x = (count - 1) / 2.0
    mean_y = sum(values) / count
    variance_x = sum((index - mean_x) ** 2 for index in range(count))
    covariance = sum(
        (index - mean_x) * (value - mean_y)
        for index, value in enumerate(values)
    )
    return mean_y + covariance / variance_x * ((count - 1) - mean_x)


def signal_direction(
    *,
    momentum: float,
    open_price: float,
    close: float,
    body_ema: float,
    allow_long: bool,
    allow_short: bool,
    use_candle_color: bool,
    use_body_filter: bool,
) -> Direction | None:
    """Return the FMZ entry direction for a completed bar.

    The original strategy deliberately buys a negative candle during positive
    momentum and sells a positive candle during negative momentum.
    """

    body = abs(close - open_price)
    bearish_bar = close < open_price
    bullish_bar = close > open_price
    body_passes = body > body_ema / 3.0 or not use_body_filter
    if (
        allow_long
        and momentum > 0.0
        and (bearish_bar or not use_candle_color)
        and body_passes
    ):
        return "LONG"
    if (
        allow_short
        and momentum < 0.0
        and (bullish_bar or not use_candle_color)
        and body_passes
    ):
        return "SHORT"
    return None


class MomentumState:
    """Maintain the rolling values required by the PineScript calculations."""

    BODY_EMA_PERIOD = 30

    def __init__(self, *, kc_length: int) -> None:
        self.kc_length = kc_length
        self.highs: deque[float] = deque(maxlen=kc_length)
        self.lows: deque[float] = deque(maxlen=kc_length)
        self.closes: deque[float] = deque(maxlen=kc_length)
        self.deviations: deque[float] = deque(maxlen=kc_length)
        self._body_seed: deque[float] = deque(maxlen=self.BODY_EMA_PERIOD)
        self.body_ema: float | None = None
        self.momentum: float | None = None
        self._last_bar_key: object | None = None

    @property
    def ready(self) -> bool:
        return self.momentum is not None and self.body_ema is not None

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        bar_key: object,
    ) -> bool:
        """Accept one unique completed bar and update Pine-compatible state."""

        if bar_key == self._last_bar_key:
            return False
        if not all(isfinite(value) for value in (open_price, high, low, close)):
            raise ValueError("bar prices must be finite")
        if low > high:
            raise ValueError("bar high must be at least bar low")
        self._last_bar_key = bar_key
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        body = abs(close - open_price)
        if self.body_ema is None:
            self._body_seed.append(body)
            if len(self._body_seed) == self.BODY_EMA_PERIOD:
                self.body_ema = sum(self._body_seed) / self.BODY_EMA_PERIOD
        else:
            alpha = 2.0 / (self.BODY_EMA_PERIOD + 1.0)
            self.body_ema += alpha * (body - self.body_ema)

        if len(self.closes) == self.kc_length:
            range_midpoint = (max(self.highs) + min(self.lows)) / 2.0
            close_average = sum(self.closes) / self.kc_length
            basis = (range_midpoint + close_average) / 2.0
            self.deviations.append(close - basis)
        if len(self.deviations) == self.kc_length:
            self.momentum = linear_regression_last(list(self.deviations))
        return True

    def reset(self) -> None:
        """Clear all accumulated bar state."""

        self.__init__(kc_length=self.kc_length)


class DualMovingAverageMomentumSqueezeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration mirroring the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult_factor: PositiveFloat = 2.0
    kc_length: PositiveInt = 20
    kc_mult_factor: PositiveFloat = 1.5
    use_candle_color: bool = True
    use_body_filter: bool = True
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAverageMomentumSqueezeStrategy(Strategy):
    """Trade the FMZ momentum and candle-body signals on completed bars.

    Strategy Refactor V3 (2026-09-25): openings use the shared managed capital
    fraction with the Runtime exposure snapshot instead of the full account
    balance; an opposite signal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with no pending orders. An added
    ``stop_loss_pct`` stop from the actual average fill is checked on completed
    bars and latches a reduce-only close until flat.
    """

    def __init__(self, config: DualMovingAverageMomentumSqueezeStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config()
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self._state = MomentumState(kc_length=config.kc_length)
        self._exit_pending = False
        self._pending_entry: OrderSide | None = None
        self._last_close: float | None = None

    def _validate_config(self) -> None:
        for field in (
            "bb_length",
            "bb_mult_factor",
            "kc_length",
            "kc_mult_factor",
            "warmup_days",
        ):
            value = getattr(self.config, field)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be positive")
        if not self.config.allow_long and not self.config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be disabled")
        required_bars = max(
            self.config.kc_length * 2 - 1,
            MomentumState.BODY_EMA_PERIOD,
        )
        required = self.config.bar_type.spec.timedelta * required_bars
        if timedelta(days=self.config.warmup_days) < required:
            raise ValueError(f"warmup_days must cover at least {required}")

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if not self._update_state(bar):
            return
        self._last_close = bar.close.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry = None
        if self._risk_exit_or_latch(bar):
            return
        if not self._state.ready or self._has_pending():
            return
        direction = signal_direction(
            momentum=self._state.momentum or 0.0,
            open_price=bar.open.as_double(),
            close=bar.close.as_double(),
            body_ema=self._state.body_ema or 0.0,
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
            use_candle_color=self.config.use_candle_color,
            use_body_filter=self.config.use_body_filter,
        )
        if direction is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction == "LONG" and is_long) or (direction == "SHORT" and is_short):
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._target(side, bar.close.as_double(), in_position=is_long or is_short)

    def _update_state(self, bar: Bar) -> bool:
        return self._state.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            bar_key=bar.ts_event,
        )

    def _risk_exit_or_latch(self, bar: Bar) -> bool:
        """Run the percent stop and the persistent exit latch; return True when handled."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar, is_long=is_long, is_short=is_short):
            self._latch_risk_exit(is_long or is_short)
            return True
        return False

    def _stop_breached(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        """Return whether a completed bar traded through the percent stop of the actual fill."""
        if not is_long and not is_short:
            return False
        average = self._average_entry()
        if average is None:
            # Position without a known fill (restart/external): exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _latch_risk_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _target(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        """Close-then-open: an opposite position is closed reduce-only before any opening."""
        if in_position:
            self._pending_entry = side
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._pending_entry = None
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the account is flat with no pending orders."""
        side = self._pending_entry
        if side is None or self._exit_pending or self._last_close is None:
            return
        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._pending_entry = None
        self._enter(side, self._last_close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def on_stop(self) -> None:
        self._exit_pending = False
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._state.reset()
        self.instrument = None
        self._exit_pending = False
        self._pending_entry = None
        self._last_close = None
