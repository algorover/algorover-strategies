from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.contingent_orders import contingent_orders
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BBMABreakthroughStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric defaults of FMZ strategy 436483."""

    instrument_id: InstrumentId
    bar_type: BarType
    bbma_length: PositiveInt = 20
    deviation: PositiveFloat = 2.0
    ema_period: PositiveInt = 50
    fast_ema_period: PositiveInt = 10
    stop_loss_percentage: PositiveFloat = 1.0
    take_profit_percentage: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


@dataclass(frozen=True)
class _Signal:
    """Return structure for one completed bar's crossover evaluation."""

    long: bool
    short: bool


class _BBMASignalState:
    """Calculate Pine-compatible close-based Bollinger and EMA crossovers."""

    def __init__(
        self,
        bbma_length: int,
        deviation: float,
        ema_period: int,
        fast_ema_period: int,
    ) -> None:
        self.bbma_length = bbma_length
        self.deviation = deviation
        self.ema_period = ema_period
        self.fast_ema_period = fast_ema_period
        self.closes: deque[float] = deque(maxlen=bbma_length)
        self.slow_ema: float | None = None
        self.fast_ema: float | None = None
        self.previous_close: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.previous_fast_ema: float | None = None

    def update(self, close: float) -> _Signal:
        """Update state and return long/short signals for the current close."""
        self.closes.append(close)
        self.slow_ema = self._next_ema(self.slow_ema, close, self.ema_period)
        self.fast_ema = self._next_ema(self.fast_ema, close, self.fast_ema_period)

        upper: float | None = None
        lower: float | None = None
        if len(self.closes) == self.bbma_length:
            basis = sum(self.closes) / self.bbma_length
            variance = sum((value - basis) ** 2 for value in self.closes) / self.bbma_length
            band_offset = self.deviation * sqrt(variance)
            upper = basis + band_offset
            lower = basis - band_offset

        long_signal = False
        short_signal = False
        if (
            upper is not None
            and lower is not None
            and self.previous_close is not None
            and self.previous_upper is not None
            and self.previous_lower is not None
            and self.previous_fast_ema is not None
            and self.slow_ema is not None
            and self.fast_ema is not None
        ):
            crossed_upper = close > upper and self.previous_close <= self.previous_upper
            crossed_lower = close < lower and self.previous_close >= self.previous_lower
            crossed_fast_up = close > self.fast_ema and self.previous_close <= self.previous_fast_ema
            crossed_fast_down = close < self.fast_ema and self.previous_close >= self.previous_fast_ema
            long_signal = crossed_upper and crossed_fast_up and close > self.slow_ema
            short_signal = crossed_lower and crossed_fast_down and close < self.slow_ema

        self.previous_close = close
        self.previous_upper = upper
        self.previous_lower = lower
        self.previous_fast_ema = self.fast_ema
        return _Signal(long=long_signal, short=short_signal)

    @staticmethod
    def _next_ema(previous: float | None, value: float, period: int) -> float:
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    def reset(self) -> None:
        self.closes.clear()
        self.slow_ema = None
        self.fast_ema = None
        self.previous_close = None
        self.previous_upper = None
        self.previous_lower = None
        self.previous_fast_ema = None


class BBMABreakthroughStrategy(Strategy):
    """Trade simultaneous Bollinger and fast-EMA breakouts on five-minute bars."""

    def __init__(self, config: BBMABreakthroughStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_state = _BBMASignalState(
            bbma_length=config.bbma_length,
            deviation=config.deviation,
            ema_period=config.ema_period,
            fast_ema_period=config.fast_ema_period,
        )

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
            self.signal_state.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        signal = self.signal_state.update(close)
        if not signal.long and not signal.short:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if signal.long and not self.portfolio.is_net_long(self.config.instrument_id):
            self._submit_bracket(OrderSide.BUY, close)
        elif signal.short and not self.portfolio.is_net_short(self.config.instrument_id):
            self._submit_bracket(OrderSide.SELL, close)

    def _submit_bracket(self, side: OrderSide, signal_close: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(signal_close)
        if quantity is None:
            return

        stop_price, take_profit_price = self._exit_prices(side, signal_close)
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit_price),
            sl_trigger_price=self.instrument.make_price(stop_price),
        )

    def _exit_prices(self, side: OrderSide, signal_close: float) -> tuple[float, float]:
        """Return (stop, take-profit): the stop on the losing side, the take-profit on the winning side.

        The source placed the stop on the winning side (a long's stop above the entry), where a
        reduce-only stop-market is already triggered when it is submitted.
        """
        stop_fraction = self.config.stop_loss_percentage / 100.0
        take_profit_fraction = self.config.take_profit_percentage / 100.0
        direction = 1.0 if side == OrderSide.BUY else -1.0
        stop_price = signal_close * (1.0 - direction * stop_fraction)
        take_profit_price = signal_close * (1.0 + direction * take_profit_fraction)
        return stop_price, take_profit_price

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bbma-breakthrough-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bbma-breakthrough-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
