"""Bar-based migration of Noro's SimpleTurtle Pine strategy."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def donchian_levels(
    highs: list[float],
    lows: list[float],
    fast_period: int,
    slow_period: int,
) -> tuple[float, float, float]:
    """Return the fast midpoint and slow upper and lower channel levels."""
    if fast_period < 1 or slow_period < 1:
        raise ValueError("Channel periods must be positive")
    if len(highs) < slow_period or len(lows) < slow_period:
        raise ValueError("Insufficient bars for the slow channel")
    fast_high = max(highs[-fast_period:])
    fast_low = min(lows[-fast_period:])
    return (fast_high + fast_low) / 2.0, max(highs[-slow_period:]), min(lows[-slow_period:])


def breakout_direction(
    open_price: float,
    high_price: float,
    low_price: float,
    slow_high: float,
    slow_low: float,
    need_long: bool,
    need_short: bool,
) -> int:
    """Resolve stop-entry touches using the bar path assumed by Pine backtests."""
    long_touched = need_long and high_price >= slow_high
    short_touched = need_short and low_price <= slow_low
    if long_touched and short_touched:
        # The second touch determines the final side after the opposite entry reverses.
        return -1 if abs(open_price - slow_high) <= abs(open_price - slow_low) else 1
    if long_touched:
        return 1
    if short_touched:
        return -1
    return 0


STRATEGY_SLUG = "turtle-trading-strategy-based-on-donchian-channels"


class DonchianTurtleConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    need_long: bool = True
    need_short: bool = True
    long_size_pct: PositiveFloat = 100.0
    short_size_pct: PositiveFloat = 100.0
    fast_period: PositiveInt = 20
    slow_period: PositiveInt = 50
    warmup_days: PositiveInt = 13
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DonchianTurtleStrategy(Strategy):
    """Trade slow-channel breakouts and preserve the source one-bar lifecycle.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source equity
    percentages become ``order_fraction`` 1.0 at venue leverage 1 times the bounded
    per-side ``long_size_pct`` / ``short_size_pct`` / 100 multiplier. The source exit is
    kept as the loss bound: any open position (including one found after a restart) is
    closed reduce-only on the next completed bar and no entry is made until the account
    is flat with nothing pending.
    """

    def __init__(self, config: DonchianTurtleConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0 < config.long_size_pct <= 100.0 or not 0.0 < config.short_size_pct <= 100.0:
            raise ValueError("long_size_pct and short_size_pct must be in (0, 100]")
        self.instrument: Instrument | None = None
        history_size = max(int(config.fast_period), int(config.slow_period)) + 1
        self._bars: deque[Bar] = deque(maxlen=history_size)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        long_position = self.portfolio.is_net_long(self.config.instrument_id)
        short_position = self.portfolio.is_net_short(self.config.instrument_id)
        if long_position or short_position:
            # The source calls close_all on every calculation after placing exits.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._bars.append(bar)
            return

        if self._has_pending() or len(self._bars) < int(self.config.slow_period):
            self._bars.append(bar)
            return

        prior_bars = list(self._bars)
        _, slow_high, slow_low = donchian_levels(
            [item.high.as_double() for item in prior_bars],
            [item.low.as_double() for item in prior_bars],
            int(self.config.fast_period),
            int(self.config.slow_period),
        )
        direction = breakout_direction(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            slow_high,
            slow_low,
            self.config.need_long,
            self.config.need_short,
        )
        self._bars.append(bar)
        if direction > 0:
            self._enter(OrderSide.BUY, bar.close.as_double(), float(self.config.long_size_pct))
        elif direction < 0:
            self._enter(OrderSide.SELL, bar.close.as_double(), float(self.config.short_size_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, size_pct: float) -> None:
        quantity = self._qty(price, size_pct / 100.0)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
