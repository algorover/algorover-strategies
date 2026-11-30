from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-pullback"


def pullback_direction(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    fast_ema: float,
    slow_ema: float,
    pullback_tolerance_bps: float,
    min_trend_spread_bps: float,
    min_body_fraction: float,
    allow_long: bool,
    allow_short: bool,
) -> str | None:
    """Check whether a completed bar confirms a trend-following pullback."""
    if min(open_price, high, low, close, fast_ema, slow_ema) <= 0.0 or high < low:
        return None

    bar_range = high - low
    body_fraction = abs(close - open_price) / bar_range if bar_range > 0.0 else 0.0
    if body_fraction < min_body_fraction:
        return None

    tolerance = pullback_tolerance_bps / 10_000.0
    trend_spread = abs(fast_ema - slow_ema) / slow_ema * 10_000.0
    if trend_spread < min_trend_spread_bps:
        return None

    # Longs must reclaim the fast EMA after a pullback; shorts use the symmetric rule.
    if (
        allow_long
        and fast_ema > slow_ema
        and low <= fast_ema * (1.0 + tolerance)
        and close > fast_ema
        and close > open_price
    ):
        return "LONG"
    if (
        allow_short
        and fast_ema < slow_ema
        and high >= fast_ema * (1.0 - tolerance)
        and close < fast_ema
        and close < open_price
    ):
        return "SHORT"
    return None


class EmaPullbackConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the EMA trend and bar pullback strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    fast_ema_period: PositiveInt = 10
    slow_ema_period: PositiveInt = 50
    pullback_tolerance_bps: PositiveFloat = 100.0
    min_trend_spread_bps: PositiveFloat = 20.0
    min_body_fraction: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 6.0
    max_hold_bars: PositiveInt = 24
    cooldown_bars: PositiveInt = 3
    allow_long: bool = False
    allow_short: bool = True
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaPullback(Strategy):
    """Enter after a single bar pulls back to and reclaims the fast EMA.

    Signals use the current completed bar and EMA values from the previous completed
    bar. This avoids a self-referential bias caused by updating the EMA with the
    current close before using that same EMA to evaluate the current pullback.

    Managed runtime contract: one position at a time, opened only when flat with
    no working orders and sized by the shared capital-fraction decision against
    the Runtime exposure snapshot. The existing percent stop is measured from
    the actual average fill on completed-bar closes; any exit (stop, target,
    trend break, holding limit, or an open position without a usable average
    fill) cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EmaPullbackConfig) -> None:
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
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._entry_reference = 0.0
        self._hold_bars = 0
        self._cooldown_remaining = 0
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period 必须小于 slow_ema_period")
        if self.config.min_body_fraction > 1.0:
            raise ValueError("min_body_fraction 必须小于等于 1")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.order_fraction > 1.0 or self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        if not 0.01 <= self.config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be in [0.01, 100)")
        if not self.config.allow_long and not self.config.allow_short:
            raise ValueError("allow_long 与 allow_short 至少启用一个")

    def _validate_warmup(self) -> None:
        required = self.signal_bar_type.spec.timedelta * self.config.slow_ema_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(
                f"warmup_days 仅提供 {available}，至少需要 {required}",
            )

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

        indicators_ready = self.fast_ema.initialized and self.slow_ema.initialized
        prior_fast = self.fast_ema.value
        prior_slow = self.slow_ema.value
        self._update_indicators(bar)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if not indicators_ready:
            return
        if self._has_pending_orders():
            return

        close = bar.close.as_double()
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._manage_position(close, is_long=True)
            return
        if self.portfolio.is_net_short(self.config.instrument_id):
            self._manage_position(close, is_long=False)
            return

        self._reset_flat_state()
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return

        direction = pullback_direction(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            fast_ema=prior_fast,
            slow_ema=prior_slow,
            pullback_tolerance_bps=self.config.pullback_tolerance_bps,
            min_trend_spread_bps=self.config.min_trend_spread_bps,
            min_body_fraction=self.config.min_body_fraction,
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        if direction == "LONG":
            self._enter(OrderSide.BUY, close)
        elif direction == "SHORT":
            self._enter(OrderSide.SELL, close)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _manage_position(self, close: float, *, is_long: bool) -> None:
        self._hold_bars += 1
        entry = self._average_entry_price() or self._entry_reference
        if entry <= 0.0:
            # Open position without a usable average fill: never leave it unprotected.
            self._cooldown_remaining = self.config.cooldown_bars
            self._run_exit_latch()
            return

        stop_pct = float(self.config.stop_loss_pct)
        target_pct = float(self.config.take_profit_pct)
        if is_long:
            stop_hit = close * 100.0 <= entry * (100.0 - stop_pct)
            target_hit = close * 100.0 >= entry * (100.0 + target_pct)
            trend_broken = close < self.slow_ema.value
        else:
            stop_hit = close * 100.0 >= entry * (100.0 + stop_pct)
            target_hit = close * 100.0 <= entry * (100.0 - target_pct)
            trend_broken = close > self.slow_ema.value

        if stop_hit or target_hit or trend_broken or self._hold_bars >= self.config.max_hold_bars:
            self._cooldown_remaining = self.config.cooldown_bars
            self._run_exit_latch()

    def _is_flat(self) -> bool:
        instrument_id = self.config.instrument_id
        return not (
            self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if not self._is_flat():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and self._is_flat() and not self._has_pending_orders():
            self._exit_pending = False

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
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

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _reset_flat_state(self) -> None:
        if self._hold_bars > 0:
            self._hold_bars = 0
            self._entry_reference = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._entry_reference = 0.0
        self._hold_bars = 0
        self._cooldown_remaining = 0
        self._exit_pending = False
