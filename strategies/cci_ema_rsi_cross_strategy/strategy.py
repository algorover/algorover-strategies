from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CciEmaRsiCrossStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the CCI, EMA, and RSI crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 20
    fast_rsi_period: PositiveInt = 9
    slow_rsi_period: PositiveInt = 20
    cci_period: PositiveInt = 20
    cci_cutoff: PositiveFloat = 50.0
    trail_offset: PositiveFloat = 0.67
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 7


class CciEmaRsiCrossStrategy(Strategy):
    """Trade RSI crossovers filtered by HLC3 CCI and the slow EMA.

    Signals use completed hourly bars. The trailing level follows the slow EMA
    by a fixed quote-price offset and may only tighten while a position is open.
    """

    def __init__(self, config: CciEmaRsiCrossStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.fast_rsi = RelativeStrengthIndex(
            config.fast_rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self.slow_rsi = RelativeStrengthIndex(
            config.slow_rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._typical_prices: deque[float] = deque(maxlen=config.cci_period)
        self._previous_fast_rsi: float | None = None
        self._previous_slow_rsi: float | None = None
        self._long_stop = 0.0
        self._short_stop = float("inf")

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
            self._advance(data)
            self._update_trailing_stops(is_long=False, is_short=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance(bar)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()

        # Pine calculates the trailing levels before processing entries.
        self._update_trailing_stops(is_long=is_long, is_short=is_short)
        if is_long and close < self._long_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short and close > self._short_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return `(long_signal, short_signal)`."""
        close = bar.close.as_double()
        previous_fast = self.fast_rsi.value if self.fast_rsi.initialized else None
        previous_slow = self.slow_rsi.value if self.slow_rsi.initialized else None

        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.fast_rsi.update_raw(close)
        self.slow_rsi.update_raw(close)
        typical = (
            bar.high.as_double() + bar.low.as_double() + close
        ) / 3.0
        self._typical_prices.append(typical)

        self._previous_fast_rsi = previous_fast
        self._previous_slow_rsi = previous_slow
        cci = self._cci()
        if (
            previous_fast is None
            or previous_slow is None
            or cci is None
            or not self.slow_ema.initialized
        ):
            return False, False

        fast = self.fast_rsi.value
        slow = self.slow_rsi.value
        crossed_up = fast > slow and previous_fast <= previous_slow
        crossed_down = fast < slow and previous_fast >= previous_slow
        long_signal = (
            cci > float(self.config.cci_cutoff)
            and crossed_up
            and close > self.slow_ema.value
        )
        short_signal = (
            cci < -float(self.config.cci_cutoff)
            and crossed_down
            and close < self.slow_ema.value
        )
        return long_signal, short_signal

    def _cci(self) -> float | None:
        if len(self._typical_prices) < self.config.cci_period:
            return None
        values = list(self._typical_prices)
        mean = sum(values) / len(values)
        deviation = sum(abs(value - mean) for value in values) / len(values)
        if deviation == 0.0:
            return 0.0
        return (values[-1] - mean) / (0.015 * deviation)

    def _update_trailing_stops(self, *, is_long: bool, is_short: bool) -> None:
        """Advance active stops while preserving Pine's reset semantics."""
        if not self.slow_ema.initialized:
            return
        if self.fast_ema.value > self.slow_ema.value or is_long:
            candidate = self.slow_ema.value - float(self.config.trail_offset)
            self._long_stop = max(candidate, self._long_stop)
        else:
            self._long_stop = 0.0
        if self.fast_ema.value < self.slow_ema.value or is_short:
            candidate = self.slow_ema.value + float(self.config.trail_offset)
            self._short_stop = min(candidate, self._short_stop)
        else:
            self._short_stop = float("inf")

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
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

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
                strategy_slug="cci-ema-rsi-cross-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-ema-rsi-cross-strategy", instrument_id=str(self.config.instrument_id),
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
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.fast_rsi.reset()
        self.slow_rsi.reset()
        self._typical_prices.clear()
        self._previous_fast_rsi = None
        self._previous_slow_rsi = None
        self._long_stop = 0.0
        self._short_stop = float("inf")

        return True
