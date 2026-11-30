from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta
from decimal import Decimal
from typing import Sequence

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def signal_direction(
    previous_fast_ema: float,
    previous_slow_ema: float,
    fast_ema: float,
    slow_ema: float,
    closes: Sequence[float],
    current_volume: float,
    previous_volumes: Sequence[float],
    volume_multiplier: float,
) -> OrderSide | None:
    """Return the FMZ entry direction, or None when any filter fails."""
    if len(closes) < 4 or not previous_volumes:
        return None

    current, one_bar_ago, two_bars_ago, three_bars_ago = closes[-4:][::-1]
    average_previous_volume = sum(previous_volumes) / len(previous_volumes)
    volume_confirmed = current_volume * volume_multiplier > average_previous_volume

    crossed_above = previous_fast_ema <= previous_slow_ema and fast_ema > slow_ema
    reversal_up = (
        current > one_bar_ago
        and one_bar_ago > two_bars_ago
        and three_bars_ago > two_bars_ago
        and current > three_bars_ago
    )
    if crossed_above and volume_confirmed and current > fast_ema and reversal_up:
        return OrderSide.BUY

    crossed_below = previous_fast_ema >= previous_slow_ema and fast_ema < slow_ema
    reversal_down = (
        current < one_bar_ago
        and one_bar_ago < two_bars_ago
        and three_bars_ago < two_bars_ago
        and current < three_bars_ago
    )
    if crossed_below and volume_confirmed and current < fast_ema and reversal_down:
        return OrderSide.SELL
    return None


class BuySellStratConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the two-hour EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 21
    volume_lookback: PositiveInt = 5
    volume_multiplier: PositiveFloat = 0.85
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class BuySellStratStrategy(Strategy):
    """Faithful bar-based migration of FMZ strategy 361966."""

    def __init__(self, config: BuySellStratConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("The fast EMA period must be less than the slow EMA period")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.closes: deque[float] = deque(maxlen=4)
        self.volumes: deque[float] = deque(maxlen=config.volume_lookback)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_fast_ema = self.fast_ema.value
        previous_slow_ema = self.slow_ema.value
        previous_volumes = tuple(self.volumes)
        self._update_state(bar)
        if not self._ready(previous_volumes) or self._has_pending_orders():
            return

        side = signal_direction(
            previous_fast_ema,
            previous_slow_ema,
            self.fast_ema.value,
            self.slow_ema.value,
            tuple(self.closes),
            bar.volume.as_double(),
            previous_volumes,
            self.config.volume_multiplier,
        )
        if side is not None and not self._already_on_side(side):
            self._submit_market_order(side)

    def _update_state(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.closes.append(close)
        self.volumes.append(bar.volume.as_double())

    def _ready(self, previous_volumes: Sequence[float]) -> bool:
        return (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and len(self.closes) == 4
            and len(previous_volumes) == self.config.volume_lookback
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _already_on_side(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_long(self.config.instrument_id)
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _submit_market_order(self, side: OrderSide) -> None:
        assert self.instrument is not None
        current_position = self.portfolio.net_position(self.config.instrument_id)
        configured_quantity = Decimal(str(self.config.quantity))
        order_quantity = configured_quantity + abs(current_position)
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _managed_quantity(self, price: float):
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
                strategy_slug="buy-sell-strat", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="buy-sell-strat", instrument_id=str(self.config.instrument_id),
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
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.closes.clear()
        self.volumes.clear()

        return True
