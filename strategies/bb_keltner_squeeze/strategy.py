from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineEma:
    """EMA seeded from the first value, matching Pine series behavior."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the current EMA."""
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        """Clear the current value."""
        self.value = None


def population_mean_std(values: list[float]) -> tuple[float, float]:
    """Return the population mean and standard deviation used by Pine stdev."""
    if not values:
        raise ValueError("values must not be empty")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, sqrt(variance)


def true_range(high: float, low: float, previous_close: float | None) -> float:
    """Return Pine true range, falling back to high-low on the first bar."""
    if previous_close is None:
        return high - low
    return max(high - low, abs(high - previous_close), abs(low - previous_close))


def midc_state(
    *,
    close: float,
    basis: float,
    deviation: float,
    bb_mult: float,
    keltner_ema: float,
    range_ema: float,
    keltner_mult: float,
) -> int:
    """Return 0 for squeeze, 1 above the BB basis, or 2 otherwise."""
    bb_upper = basis + bb_mult * deviation
    keltner_upper = keltner_ema + keltner_mult * range_ema
    if keltner_upper > bb_upper:
        return 0
    return 1 if close > basis else 2


def transition_action(previous_midc: int | None, current_midc: int) -> str | None:
    """Map the FMZ midc transition to LONG, SHORT, CLOSE, or no action."""
    if previous_midc is None:
        return None
    if previous_midc == 0:
        if current_midc == 1:
            return "LONG"
        if current_midc == 2:
            return "SHORT"
        return None
    if previous_midc != current_midc:
        return "CLOSE"
    return None


class BbKeltnerSqueezeConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ BB Keltner Squeeze strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    use_true_range: bool = True
    keltner_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 1


class BbKeltnerSqueeze(Strategy):
    """Bar-based port of the FMZ BB Keltner Squeeze strategy.

    The source defines squeeze only with the upper Keltner and Bollinger bands.
    A position opens when midc leaves squeeze and closes on the next midc state
    change. The source contains no stop-loss or take-profit instructions.
    """

    def __init__(self, config: BbKeltnerSqueezeConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=config.length)
        self._close_ema = PineEma(config.length)
        self._range_ema = PineEma(config.length)
        self._previous_close: float | None = None
        self._previous_midc: int | None = None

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
            current_midc = self._update_state(data)
            if current_midc is not None:
                self._previous_midc = current_midc

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        current_midc = self._update_state(bar)
        if current_midc is None:
            return

        action = transition_action(self._previous_midc, current_midc)
        self._previous_midc = current_midc
        if action is None or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if action == "CLOSE":
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long or is_short:
            return
        if action == "LONG":
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif action == "SHORT":
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_state(self, bar: Bar) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        range_value = (
            true_range(high, low, self._previous_close)
            if self.config.use_true_range
            else high - low
        )
        self._previous_close = close
        self._closes.append(close)
        close_ema = self._close_ema.update(close)
        range_ema = self._range_ema.update(range_value)
        if len(self._closes) < self.config.length or close_ema is None or range_ema is None:
            return None
        basis, deviation = population_mean_std(list(self._closes))
        current_midc = midc_state(
            close=close,
            basis=basis,
            deviation=deviation,
            bb_mult=float(self.config.bb_mult),
            keltner_ema=close_ema,
            range_ema=range_ema,
            keltner_mult=float(self.config.keltner_mult),
        )
        return current_midc

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-keltner-squeeze', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-keltner-squeeze', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._close_ema.reset()
        self._range_ema.reset()
        self._previous_close = None
        self._previous_midc = None
