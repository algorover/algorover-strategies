from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "redk-volume-accelerated-directional-energy-ratio"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a Pine-compatible WMA after a complete window is available."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


class MovingAverage:
    """Track the SMA, EMA, or WMA variants accepted by the FMZ source."""

    def __init__(self, length: int, kind: str) -> None:
        if length < 1:
            raise ValueError("Moving-average length must be positive")
        if kind not in {"SMA", "EMA", "WMA"}:
            raise ValueError(f"Unsupported moving-average type: {kind}")
        self.length = length
        self.kind = kind
        self.values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if self.kind == "EMA" and self.value is not None:
            alpha = 2.0 / (self.length + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
            return self.value
        if len(self.values) < self.length:
            return None
        if self.kind == "SMA" or self.kind == "EMA":
            self.value = sum(self.values) / self.length
        else:
            self.value = weighted_moving_average(list(self.values), self.length)
        return self.value


def crossing_signal(previous: float | None, current: float) -> str | None:
    """Return the Pine zero-crossing direction for a completed signal value."""
    if previous is None:
        return None
    if current > 0.0 and previous <= 0.0:
        return "LONG"
    if current < 0.0 and previous >= 0.0:
        return "SHORT"
    return None


class VaderSignal:
    """Convert completed OHLCV bars into the source's VADER zero-crossing signal."""

    def __init__(
        self,
        *,
        length: int,
        der_average: int,
        ma_type: str,
        smooth: int,
        sentiment_length: int,
        volume_calculation: str,
        volume_lookback: int,
    ) -> None:
        if volume_calculation not in {"Relative", "Full", "None"}:
            raise ValueError(f"Unsupported volume calculation: {volume_calculation}")
        self.volume_calculation = volume_calculation
        self.volume_lookback = volume_lookback
        self.volumes: deque[float] = deque(maxlen=volume_lookback * 2 - 1)
        self.rolling_lows: deque[float] = deque(maxlen=volume_lookback)
        self.rolling_highs: deque[float] = deque(maxlen=volume_lookback)
        self.highs: deque[float] = deque(maxlen=2)
        self.lows: deque[float] = deque(maxlen=2)
        self.previous_close: float | None = None
        self.previous_energy: float | None = None
        self.previous_signal: float | None = None
        self.average_volume = MovingAverage(length, ma_type)
        self.demand_energy = MovingAverage(length, ma_type)
        self.supply_energy = MovingAverage(length, ma_type)
        self.demand_ratio = MovingAverage(der_average, "WMA")
        self.supply_ratio = MovingAverage(der_average, "WMA")
        self.net_signal = MovingAverage(smooth, "WMA")
        self.sentiment_demand = MovingAverage(sentiment_length, "WMA")
        self.sentiment_supply = MovingAverage(sentiment_length, "WMA")
        self.sentiment_signal = MovingAverage(smooth, "WMA")
        self.last_sentiment: float | None = None

    def update(self, *, high: float, low: float, close: float, volume: float) -> str | None:
        """Return LONG or SHORT only when the smoothed net energy crosses zero."""
        volume_factor = self._volume_factor(volume)
        average_volume = self.average_volume.value
        if math.isfinite(volume_factor):
            average_volume = self.average_volume.update(volume_factor)
        self.highs.append(high)
        self.lows.append(low)
        energy: float | None = None
        if self.previous_close is not None and len(self.highs) == 2:
            radius = (max(self.highs) - min(self.lows)) / 2.0
            if radius != 0.0:
                ratio = max(-1.0, min(1.0, (close - self.previous_close) / radius))
                candidate = ratio * volume_factor
                if math.isfinite(candidate):
                    energy = candidate
        self.previous_close = close

        # Pine fixnan carries the latest finite directional-energy value forward.
        if energy is None:
            energy = self.previous_energy
        else:
            self.previous_energy = energy
        if energy is None:
            return None
        demand = self.demand_energy.update(max(energy, 0.0))
        supply = self.supply_energy.update(max(-energy, 0.0))
        if average_volume is None or demand is None or supply is None or average_volume == 0.0:
            return None
        demand_ratio = self.demand_ratio.update(demand / average_volume)
        supply_ratio = self.supply_ratio.update(supply / average_volume)
        if demand_ratio is None or supply_ratio is None:
            return None

        sentiment_demand = self.sentiment_demand.update(demand / average_volume)
        sentiment_supply = self.sentiment_supply.update(supply / average_volume)
        if sentiment_demand is not None and sentiment_supply is not None:
            self.last_sentiment = self.sentiment_signal.update(
                100.0 * (sentiment_demand - sentiment_supply),
            )

        current_signal = self.net_signal.update(100.0 * (demand_ratio - supply_ratio))
        if current_signal is None:
            return None
        side = crossing_signal(self.previous_signal, current_signal)
        self.previous_signal = current_signal
        return side

    def _volume_factor(self, volume: float) -> float:
        """Return the source's nested stochastic relative-volume factor."""
        if self.volume_calculation == "None" or not math.isfinite(volume):
            return 1.0
        if self.volume_calculation == "Full":
            return volume
        self.volumes.append(volume)
        recent = list(self.volumes)[-self.volume_lookback :]
        self.rolling_lows.append(min(recent))
        self.rolling_highs.append(max(recent))
        lowest = min(self.rolling_lows)
        highest = max(self.rolling_highs)
        if highest == lowest:
            return math.nan
        return (volume - lowest) / (highest - lowest)


class RedkVolumeAcceleratedDirectionalEnergyRatioConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 364036 VADER execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    length: PositiveInt = 9
    der_average: PositiveInt = 5
    ma_type: str = "WMA"
    smooth: PositiveInt = 3
    show_sentiment: bool = False
    sentiment_length: PositiveInt = 20
    volume_calculation: str = "Relative"
    volume_lookback: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.7e-05


class RedkVolumeAcceleratedDirectionalEnergyRatio(Strategy):
    """Reverse a net position when FMZ 364036 VADER crosses its zero line.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the source fixed one-unit ``quantity`` maps to
    ``order_fraction`` at the benchmark-window median HYPEUSDT close and venue leverage
    10. The source one-order doubled-quantity reversal is replaced by a reduce-only
    close first, with the new entry deferred until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RedkVolumeAcceleratedDirectionalEnergyRatioConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> VaderSignal:
        """Return a fresh VADER state for startup and engine resets."""
        return VaderSignal(
            length=self.config.length,
            der_average=self.config.der_average,
            ma_type=self.config.ma_type,
            smooth=self.config.smooth,
            sentiment_length=self.config.sentiment_length,
            volume_calculation=self.config.volume_calculation,
            volume_lookback=self.config.volume_lookback,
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        side = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if side is None or self._has_pending_orders():
            return
        # Same-side signals are ignored, as in the source.
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        order_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (order_side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(order_side, close)

    def _advance(self, bar: Bar) -> str | None:
        return self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
