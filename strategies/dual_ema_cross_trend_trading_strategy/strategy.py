from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-cross-trend-trading-strategy"


def long_entry_signal(
    *,
    previous_close: float,
    previous_fast_ema: float,
    previous_slow_ema: float,
    close: float,
    fast_ema: float,
    slow_ema: float,
) -> bool:
    """Return the source's strict long-only EMA breakout signal."""

    return (
        previous_close < previous_fast_ema
        and previous_close > previous_slow_ema
        and close > fast_ema
        and fast_ema > slow_ema
    )


class _RollingHighest:
    """Track the highest value in the source's inclusive rolling window."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float:
        self._values.append(value)
        return max(self._values)


class DualEmaCrossTrendTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 30
    slow_length: PositiveInt = 60
    take_profit_lookback: PositiveInt = 10
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualEmaCrossTrendTradingStrategy(Strategy):
    """Trade the source's long EMA breakout with fixed signal-bar exits.

    A long entry requires price to move from strictly below the fast EMA to
    above it while remaining inside an established fast-over-slow uptrend.
    The stop is the slow EMA and the limit is the rolling highest high; both
    prices are captured on the signal bar, matching the single source exit
    instruction rather than trailing after entry.

    Managed runtime: one long position sized by ``capital_fraction_decision`` against the
    Runtime exposure snapshot. The source slow-EMA stop and rolling-high target are kept;
    a hit (or a long position with no known exit levels, e.g. after a restart) latches a
    reduce-only exit (cancel orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces balance x
    notional_fraction; exit latch and fail-closed exit levels.
    """

    def __init__(self, config: DualEmaCrossTrendTradingStrategyConfig) -> None:
        super().__init__(config)
        if int(config.fast_length) >= int(config.slow_length):
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self._exit_pending = False
        self._deferred_entry = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_length))
        self._highest_high = _RollingHighest(int(config.take_profit_lookback))
        self._previous_close: float | None = None
        self._previous_fast_ema: float | None = None
        self._previous_slow_ema: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        instrument_id = self.config.instrument_id
        signal, stop_price, take_profit_price = self._advance(bar)
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending or (
            is_long and self._exit_hit(high=bar.high.as_double(), low=bar.low.as_double())
        ):
            self._clear_exit_prices()
            if self._latch_exit(is_long):
                return
            is_long = False

        if not signal or self._has_pending():
            return
        if not is_long and self.portfolio.net_position(instrument_id) == 0:
            self._stop_price = stop_price
            self._take_profit_price = take_profit_price
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, float, float]:
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        highest_high = self._highest_high.update(bar.high.as_double())
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            return False, 0.0, 0.0

        fast_ema = float(self._fast_ema.value)
        slow_ema = float(self._slow_ema.value)
        previous_close = self._previous_close
        previous_fast_ema = self._previous_fast_ema
        previous_slow_ema = self._previous_slow_ema
        self._previous_close = close
        self._previous_fast_ema = fast_ema
        self._previous_slow_ema = slow_ema
        if (
            previous_close is None
            or previous_fast_ema is None
            or previous_slow_ema is None
        ):
            return False, 0.0, 0.0

        signal = long_entry_signal(
            previous_close=previous_close,
            previous_fast_ema=previous_fast_ema,
            previous_slow_ema=previous_slow_ema,
            close=close,
            fast_ema=fast_ema,
            slow_ema=slow_ema,
        )
        return signal, slow_ema, highest_high

    def _exit_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # A long position without known exit levels fails closed.
            return True
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_exit_prices(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            self._clear_exit_prices()
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_exit_prices()
