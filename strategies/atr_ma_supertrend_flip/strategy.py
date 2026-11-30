from __future__ import annotations

from collections import deque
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
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class PineSupertrendState:
    """Reproduce the source Pine v3 Supertrend recurrence bar by bar."""

    def __init__(self, period: int, factor: float) -> None:
        if period <= 0:
            raise ValueError("Supertrend period must be positive")
        if factor < 1.0:
            raise ValueError("Supertrend factor must be at least one")
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> int | None:
        """Consume one bar and return the current direction after ATR warm-up."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        previous_close = self.previous_close
        self.previous_close = close

        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        up = middle - self.factor * self.atr
        down = middle + self.factor * self.atr
        if self.trend_up is None or self.trend_down is None or previous_close is None:
            self.trend_up = up
            self.trend_down = down
            self.trend = 1
            return self.trend

        previous_up = self.trend_up
        previous_down = self.trend_down
        self.trend_up = max(up, previous_up) if previous_close > previous_up else up
        self.trend_down = min(down, previous_down) if previous_close < previous_down else down
        if close > previous_down:
            self.trend = 1
        elif close < previous_up:
            self.trend = -1
        return self.trend

    def reset(self) -> None:
        """Clear rolling state while retaining the configured source parameters."""
        self.__init__(self.period, self.factor)


def trend_flip_signal(previous_trend: int | None, trend: int | None) -> str | None:
    """Return the source entry side only when the Supertrend direction flips."""
    if previous_trend == -1 and trend == 1:
        return "LONG"
    if previous_trend == 1 and trend == -1:
        return "SHORT"
    return None


def source_bracket_distances(
    atr_length: int,
    stop_loss_factor: float,
    profit_factor: float,
) -> tuple[None, None]:
    """Represent the inactive exits caused by the source's self-comparisons.

    The Pine code compares `strategy.position_size` with itself for both entry
    detectors. Both conditions are always false, so `valuewhen` never obtains
    an ATR value and neither exit distance becomes active.
    """
    if atr_length <= 0:
        raise ValueError("Exit ATR length must be positive")
    if stop_loss_factor < 0.0 or profit_factor < 0.0:
        raise ValueError("Exit factors must be non-negative")
    return None, None


class AtrMaSupertrendFlipStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ 433946 daily Supertrend flip strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    factor: PositiveFloat = 3.0
    supertrend_period: PositiveInt = 7
    atr_length: PositiveInt = 14
    stop_loss_factor: float = 1.5
    profit_factor: float = 1.0
    warmup_days: PositiveInt = 14
    trade_start_ns: PositiveInt = 1


class AtrMaSupertrendFlipStrategy(Strategy):
    """Trade both directions on the source Supertrend's daily trend flips."""

    def __init__(self, config: AtrMaSupertrendFlipStrategyConfig) -> None:
        super().__init__(config)
        if config.factor < 1.0:
            raise ValueError("Supertrend factor must be at least one")
        source_bracket_distances(
            config.atr_length,
            config.stop_loss_factor,
            config.profit_factor,
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrend = PineSupertrendState(config.supertrend_period, config.factor)
        self.previous_trend: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        trend = self.supertrend.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        signal = trend_flip_signal(self.previous_trend, trend)
        if trend is not None:
            self.previous_trend = trend
        if allow_orders and signal is not None and not self._has_pending_orders():
            self._enter(signal, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, signal: str, price: float) -> None:
        """Submit one contract, doubling it only when reversing a net position."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (signal == "LONG" and is_long) or (signal == "SHORT" and is_short):
            return
        reversing = (signal == "LONG" and is_short) or (signal == "SHORT" and is_long)
        quantity = self._qty(price, 2.0 if reversing else 1.0)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if signal == "LONG" else OrderSide.SELL,
                quantity=quantity,
            )
        )

    def _qty(self, price: float, multiplier: float = 1.0):
        assert self.instrument is not None
        equity, gross, reserved = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=multiplier)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None), min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="atr-ma-supertrend-flip", error=exc, instrument_id=str(self.config.instrument_id)); return None
        emit_order_sizing_approved(strategy_slug="atr-ma-supertrend-flip", instrument_id=str(self.config.instrument_id), context={"quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.supertrend.reset()
        self.previous_trend = None
