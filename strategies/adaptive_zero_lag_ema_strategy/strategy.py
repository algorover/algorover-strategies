from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AdaptiveZeroLagSignal:
    """Reproduce the completed-bar AZLEMA calculations from FMZ 426143."""

    def __init__(
        self,
        *,
        period: int,
        adaptive: bool,
        gain_limit: int,
        threshold: float,
    ) -> None:
        if period < 1:
            raise ValueError("period must be positive")
        if gain_limit < 0:
            raise ValueError("gain_limit cannot be negative")
        self.period = period
        self.adaptive = adaptive
        self.gain_limit = gain_limit
        self.threshold = threshold
        self.sources: deque[float] = deque(maxlen=109)
        self.deltas: deque[float] = deque(maxlen=101)
        self.previous_v1 = 0.0
        self.previous_s2 = 0.0
        self.previous_s3 = 0.0
        self.previous_inst: float | None = None
        self.previous_length = 0.0
        self.previous_ema = 0.0
        self.previous_ec = 0.0
        self.previous_difference: float | None = None

    def update(self, source: float) -> str | None:
        """Return LONG or SHORT only when EC crosses EMA with the FMZ threshold."""
        self.sources.append(source)
        effective_period = self._effective_period(source)
        if effective_period is None or effective_period < 1:
            self.previous_difference = None
            return None

        alpha = 2.0 / (effective_period + 1.0)
        ema = alpha * source + (1.0 - alpha) * self.previous_ema
        least_error = 1_000_000.0
        best_gain = 0.0
        for index in range(-self.gain_limit, self.gain_limit + 1):
            gain = index / 10.0
            candidate = alpha * (ema + gain * (source - self.previous_ec)) + (
                1.0 - alpha
            ) * self.previous_ec
            error = abs(source - candidate)
            if error < least_error:
                least_error = error
                best_gain = gain

        ec = alpha * (ema + best_gain * (source - self.previous_ec)) + (
            1.0 - alpha
        ) * self.previous_ec
        difference = ec - ema
        signal = None
        threshold_passed = source != 0.0 and 100.0 * least_error / source > self.threshold
        if self.previous_difference is not None and threshold_passed:
            if difference > 0.0 and self.previous_difference <= 0.0:
                signal = "LONG"
            elif difference < 0.0 and self.previous_difference >= 0.0:
                signal = "SHORT"

        self.previous_ema = ema
        self.previous_ec = ec
        self.previous_difference = difference
        return signal

    def _effective_period(self, source: float) -> int | None:
        """Return the fixed period or Pine-compatible cosine IFM period."""
        if not self.adaptive:
            return self.period
        if len(self.sources) <= 7:
            return None

        v1 = source - self.sources[-8]
        s2 = 0.2 * (self.previous_v1 + v1) ** 2 + 0.8 * self.previous_s2
        s3 = 0.2 * (self.previous_v1 - v1) ** 2 + 0.8 * self.previous_s3
        v2 = math.sqrt(s3 / s2) if s2 != 0.0 else 0.0
        delta = 2.0 * math.atan(v2) if s3 != 0.0 else 0.0
        self.deltas.append(delta)
        self.previous_v1 = v1
        self.previous_s2 = s2
        self.previous_s3 = s3
        if len(self.deltas) < 101:
            return None

        accumulated = 0.0
        instantaneous: float | None = None
        for index, historical_delta in enumerate(reversed(self.deltas)):
            accumulated += historical_delta
            if accumulated > 2.0 * math.pi and instantaneous is None:
                instantaneous = float(index - 1)
        if instantaneous is None:
            instantaneous = self.previous_inst
        if instantaneous is None:
            return None

        length = 0.25 * instantaneous + 0.75 * self.previous_length
        self.previous_inst = instantaneous
        self.previous_length = length
        return math.floor(length + 0.5)


def source_price(bar: Bar, name: str) -> float:
    """Return one of the price sources offered by the original FMZ input."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    sources = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close * 2.0) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class AdaptiveZeroLagEmaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 426143 execution configuration for two-hour completed bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    source: str = "close"
    period: PositiveInt = 20
    adaptive: bool = True
    gain_limit: PositiveInt = 15
    threshold: PositiveFloat = 0.03
    fixed_sl_points: PositiveFloat = 50.0
    fixed_tp_points: PositiveFloat = 10.0
    risk: PositiveFloat = 0.01
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 10


class AdaptiveZeroLagEmaStrategy(Strategy):
    """Reverse a net position on qualified EC and EMA crossings from FMZ 426143."""

    def __init__(self, config: AdaptiveZeroLagEmaStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()

    def _new_signal(self) -> AdaptiveZeroLagSignal:
        """Return clean recursive state for startup and engine resets."""
        return AdaptiveZeroLagSignal(
            period=self.config.period,
            adaptive=self.config.adaptive,
            gain_limit=self.config.gain_limit,
            threshold=self.config.threshold,
        )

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
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        side = self.signal.update(source_price(bar, self.config.source))
        if allow_orders and side is not None and not self._has_pending_orders():
            self._enter(side, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: str, price: float) -> None:
        """Ignore same-side signals and use one net market order for a reversal."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        reversing = (side == "LONG" and is_short) or (side == "SHORT" and is_long)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=2.0 if reversing else 1.0,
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
            emit_order_sizing_rejection(strategy_slug="adaptive-zero-lag-ema-strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(
            strategy_slug="adaptive-zero-lag-ema-strategy",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
