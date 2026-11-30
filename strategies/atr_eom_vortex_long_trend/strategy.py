from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from algorover_backtest_core.order_sizing import capital_fraction_decision, round_order_quantity, validate_order_minimums


class AtrEomVortexLongTrendConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ ATR, EOM, and Vortex trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 10
    ema_atr_length: PositiveInt = 5
    eom_length: PositiveInt = 10
    vortex_length: PositiveInt = 10
    warmup_days: PositiveInt = 20


class _RollingWindow:
    """Maintain a fixed-width window and expose Pine-style sum and mean values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def total(self) -> float | None:
        if not self.initialized:
            return None
        return sum(self.values)

    @property
    def mean(self) -> float | None:
        total = self.total
        if total is None:
            return None
        return total / self.period

    def update(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _WilderMovingAverage:
    """Match Pine RMA initialization with an SMA seed and Wilder updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed = _RollingWindow(period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.update(value)
            self.value = self.seed.mean
        else:
            self.value = ((self.period - 1.0) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.seed.reset()
        self.value = None


class _ExponentialMovingAverage:
    """Match Pine EMA initialization with an SMA seed and recursive updates."""

    def __init__(self, period: int) -> None:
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
    """Signal and indicator values produced for one completed bar."""

    ready: bool
    enter_long: bool
    exit_long: bool
    atr: float | None
    ema_atr: float | None
    eom: float | None
    average_vortex: float | None


def _signal_direction(
    atr: float,
    ema_atr: float,
    eom: float,
    average_vortex: float,
) -> tuple[bool, bool]:
    """Return the original mutually exclusive long-entry and long-exit signals."""
    enter_long = atr > ema_atr and eom > 0.0 and average_vortex > 1.0
    exit_long = atr < ema_atr and eom < 0.0 and average_vortex < 1.0
    return enter_long, exit_long


class _AtrEomVortexSignals:
    """Calculate the original Pine indicators from completed OHLCV bars."""

    def __init__(
        self,
        atr_length: int,
        ema_atr_length: int,
        eom_length: int,
        vortex_length: int,
    ) -> None:
        self.atr = _WilderMovingAverage(atr_length)
        self.ema_atr = _ExponentialMovingAverage(ema_atr_length)
        self.eom_values = _RollingWindow(eom_length)
        self.vortex_plus = _RollingWindow(vortex_length)
        self.vortex_minus = _RollingWindow(vortex_length)
        self.vortex_true_ranges = _RollingWindow(vortex_length)
        self.previous_close: float | None = None
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_hl2: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> _SignalSnapshot:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )

        atr = self.atr.update(true_range)
        ema_atr = self.ema_atr.update(atr) if atr is not None else self.ema_atr.value

        hl2 = (high + low) / 2.0
        if self.previous_hl2 is not None and volume != 0.0:
            self.eom_values.update(10.0 * (hl2 - self.previous_hl2) * (high - low) / volume)
        eom = self.eom_values.mean

        if self.previous_high is not None and self.previous_low is not None:
            self.vortex_plus.update(abs(high - self.previous_low))
            self.vortex_minus.update(abs(low - self.previous_high))
        self.vortex_true_ranges.update(true_range)

        plus_total = self.vortex_plus.total
        minus_total = self.vortex_minus.total
        true_range_total = self.vortex_true_ranges.total
        average_vortex = None
        if (
            plus_total is not None
            and minus_total is not None
            and true_range_total is not None
            and true_range_total != 0.0
        ):
            average_vortex = (plus_total + minus_total) / (2.0 * true_range_total)

        ready = atr is not None and ema_atr is not None and eom is not None and average_vortex is not None
        enter_long = False
        exit_long = False
        if ready:
            enter_long, exit_long = _signal_direction(
                atr=atr,  # type: ignore[arg-type]
                ema_atr=ema_atr,  # type: ignore[arg-type]
                eom=eom,  # type: ignore[arg-type]
                average_vortex=average_vortex,  # type: ignore[arg-type]
            )

        self.previous_close = close
        self.previous_high = high
        self.previous_low = low
        self.previous_hl2 = hl2
        return _SignalSnapshot(
            ready=ready,
            enter_long=enter_long,
            exit_long=exit_long,
            atr=atr,
            ema_atr=ema_atr,
            eom=eom,
            average_vortex=average_vortex,
        )

    def reset(self) -> None:
        self.atr.reset()
        self.ema_atr.reset()
        self.eom_values.reset()
        self.vortex_plus.reset()
        self.vortex_minus.reset()
        self.vortex_true_ranges.reset()
        self.previous_close = None
        self.previous_high = None
        self.previous_low = None
        self.previous_hl2 = None


class AtrEomVortexLongTrend(Strategy):
    """Trade the FMZ daily long-only ATR, EOM, and Vortex trend signals."""

    def __init__(self, config: AtrEomVortexLongTrendConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signals = _AtrEomVortexSignals(
            atr_length=config.atr_length,
            ema_atr_length=config.ema_atr_length,
            eom_length=config.eom_length,
            vortex_length=config.vortex_length,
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
        if self.portfolio.is_flat(self.config.instrument_id) and snapshot.enter_long:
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
        """Return the equity-sized quantity, or None when sizing is unavailable."""
        assert self.instrument is not None
        try:
            s = sizing_snapshot(self, price=price)
            d = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=s.current_equity, current_gross_exposure=s.current_gross_exposure, reserved_open_order_exposure=s.reserved_open_order_exposure, max_equivalent_leverage=self.config.max_equivalent_leverage)
            q = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda x: self.instrument.make_qty(x, round_down=True))
            validate_order_minimums(quantity=float(q), price=price, contract_multiplier=float(self.instrument.multiplier))
            return q
        except Exception:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
