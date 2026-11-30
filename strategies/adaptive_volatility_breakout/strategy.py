from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import log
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
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AdaptiveVolatilityBreakoutConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ adaptive volatility breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    vfi_length: PositiveInt = 130
    cutoff_coefficient: PositiveFloat = 0.2
    volume_cutoff_multiplier: PositiveFloat = 2.5
    vfi_signal_length: PositiveInt = 5
    warmup_days: PositiveInt = 7


class _RollingWindow:
    """Maintain fixed-width values and expose population statistics."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def mean(self) -> float | None:
        if not self.initialized:
            return None
        return sum(self.values) / self.period

    @property
    def total(self) -> float | None:
        if not self.initialized:
            return None
        return sum(self.values)

    @property
    def standard_deviation(self) -> float | None:
        mean = self.mean
        if mean is None:
            return None
        return sqrt(sum((value - mean) ** 2 for value in self.values) / self.period)

    def update(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _ExponentialMovingAverage:
    """Match Pine EMA initialization with an SMA seed and recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.seed = _RollingWindow(period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.update(value)
            self.value = self.seed.mean
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.reset()
        self.value = None


@dataclass(frozen=True)
class _SignalSnapshot:
    """Signal output produced for one completed bar."""

    ready: bool
    enter_long: bool
    exit_long: bool


class _AdaptiveVolatilitySignals:
    """Calculate the original Pine indicators from completed OHLCV bars."""

    def __init__(
        self,
        vfi_length: int,
        cutoff_coefficient: float,
        volume_cutoff_multiplier: float,
        vfi_signal_length: int,
    ) -> None:
        self.cutoff_coefficient = cutoff_coefficient
        self.volume_cutoff_multiplier = volume_cutoff_multiplier
        self.log_returns = _RollingWindow(30)
        self.volumes = _RollingWindow(vfi_length)
        self.vcp_values = _RollingWindow(vfi_length)
        self.closes = _RollingWindow(20)
        self.ema20 = _ExponentialMovingAverage(20)
        self.ema50 = _ExponentialMovingAverage(50)
        self.ediff = _ExponentialMovingAverage(20)
        self.vfima = _ExponentialMovingAverage(vfi_signal_length)
        self.previous_typical: float | None = None
        self.previous_close: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> _SignalSnapshot:
        typical = (high + low + close) / 3.0
        previous_volume_average = self.volumes.mean
        if self.previous_typical is not None and typical > 0.0 and self.previous_typical > 0.0:
            self.log_returns.update(log(typical) - log(self.previous_typical))
        volatility = self.log_returns.standard_deviation
        self.volumes.update(volume)

        if volatility is not None and previous_volume_average is not None and previous_volume_average > 0.0:
            cutoff = self.cutoff_coefficient * volatility * close
            capped_volume = min(volume, previous_volume_average * self.volume_cutoff_multiplier)
            money_flow = typical - self.previous_typical  # type: ignore[operator]
            signed_volume = capped_volume if money_flow > cutoff else -capped_volume if money_flow < -cutoff else 0.0
            self.vcp_values.update(signed_volume)

        vfi_total = self.vcp_values.total
        vfi = None
        if vfi_total is not None and previous_volume_average is not None and previous_volume_average > 0.0:
            vfi = vfi_total / previous_volume_average
        vfima = self.vfima.update(vfi) if vfi is not None else self.vfima.value

        ema20 = self.ema20.update(close)
        ema50 = self.ema50.update(close)
        diff = None
        if ema20 is not None and ema50 is not None and ema20 != 0.0:
            diff = (ema20 - ema50) * 100.0 / ema20
        ediff = self.ediff.update(diff) if diff is not None else self.ediff.value

        self.closes.update(close)
        basis = self.closes.mean
        deviation = self.closes.standard_deviation
        upper = basis + 1.5 * deviation if basis is not None and deviation is not None else None
        lower = basis - 1.5 * deviation if basis is not None and deviation is not None else None

        crossed_above = self._crossed_above(close, upper)
        crossed_below = self._crossed_below(close, lower)
        trend_entry = bool(crossed_above and diff is not None and ediff is not None and diff > ediff and diff > 0.0)
        vfi_entry = bool(
            upper is not None
            and close > upper
            and ((vfi is not None and vfi > 0.0) or (vfima is not None and vfima > 0.0) or (ediff is not None and ediff > 0.05))
            and ((vfi is not None and vfi < 14.0) or (vfima is not None and vfima < 14.0))
        )
        exit_long = bool(
            crossed_below
            or (vfi is not None and vfi > 19.0)
            or (vfima is not None and vfima > 19.0)
            or (diff is not None and ediff is not None and diff < ediff + 0.01)
        )

        ready = upper is not None and lower is not None
        self.previous_typical = typical
        self.previous_close = close
        self.previous_upper = upper
        self.previous_lower = lower
        return _SignalSnapshot(ready=ready, enter_long=trend_entry or vfi_entry, exit_long=exit_long)

    def _crossed_above(self, close: float, upper: float | None) -> bool:
        return bool(
            upper is not None
            and self.previous_close is not None
            and self.previous_upper is not None
            and self.previous_close <= self.previous_upper
            and close > upper
        )

    def _crossed_below(self, close: float, lower: float | None) -> bool:
        return bool(
            lower is not None
            and self.previous_close is not None
            and self.previous_lower is not None
            and self.previous_close >= self.previous_lower
            and close < lower
        )

    def reset(self) -> None:
        self.log_returns.reset()
        self.volumes.reset()
        self.vcp_values.reset()
        self.closes.reset()
        self.ema20.reset()
        self.ema50.reset()
        self.ediff.reset()
        self.vfima.reset()
        self.previous_typical = None
        self.previous_close = None
        self.previous_upper = None
        self.previous_lower = None


class AdaptiveVolatilityBreakout(Strategy):
    """Trade the FMZ long-only volatility breakout and reversal exits."""

    def __init__(self, config: AdaptiveVolatilityBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signals = _AdaptiveVolatilitySignals(
            vfi_length=config.vfi_length,
            cutoff_coefficient=config.cutoff_coefficient,
            volume_cutoff_multiplier=config.volume_cutoff_multiplier,
            vfi_signal_length=config.vfi_signal_length,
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
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        snapshot = self._update_signals(bar)
        if not snapshot.ready:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            if snapshot.exit_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self.portfolio.is_flat(self.config.instrument_id) and snapshot.enter_long and not snapshot.exit_long:
            self._enter_long(bar.close.as_double())

    def _update_signals(self, bar: Bar) -> _SignalSnapshot:
        """Return the signal snapshot after consuming one completed bar."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _enter_long(self, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Return a managed quantity after current exposure and minimum checks."""
        assert self.instrument is not None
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
            emit_order_sizing_rejection(
                strategy_slug="adaptive-volatility-breakout",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-volatility-breakout",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
