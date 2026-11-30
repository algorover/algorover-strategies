from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""

    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""

    return previous_left >= previous_right and left < right


class _RollingValues:
    """Maintain a fixed-size numeric window for Pine-compatible calculations."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: list[float] = []

    def update(self, value: float) -> None:
        self.values.append(value)
        if len(self.values) > self.period:
            self.values.pop(0)

    @property
    def ready(self) -> bool:
        return len(self.values) == self.period


class _RollingSma(_RollingValues):
    def update_value(self, value: float) -> float | None:
        self.update(value)
        return sum(self.values) / self.period if self.ready else None


class _RollingExtreme(_RollingValues):
    def __init__(self, period: int, *, highest: bool) -> None:
        super().__init__(period)
        self._highest = highest

    def update_value(self, value: float) -> float | None:
        self.update(value)
        if not self.ready:
            return None
        return max(self.values) if self._highest else min(self.values)


class _RollingVwma:
    """Volume-weighted moving average with a full-window warm-up."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: list[tuple[float, float]] = []

    def update(self, value: float, volume: float) -> float | None:
        self._values.append((value, volume))
        if len(self._values) > self._period:
            self._values.pop(0)
        if len(self._values) < self._period:
            return None
        denominator = sum(weight for _, weight in self._values)
        if denominator == 0.0:
            return None
        return sum(item * weight for item, weight in self._values) / denominator


class _WilderRma:
    """Pine-compatible Wilder moving average with an SMA seed."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
        else:
            self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value


class _PineRsi:
    """RSI using separate Wilder averages for gains and losses."""

    def __init__(self, period: int) -> None:
        self._gains = _WilderRma(period)
        self._losses = _WilderRma(period)
        self._previous: float | None = None

    def update(self, value: float) -> float | None:
        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
        average_gain = self._gains.update(max(change, 0.0))
        average_loss = self._losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        ratio = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + ratio)


@dataclass(frozen=True)
class _Zones:
    high: float
    low: float
    basis: float
    stop_high: float
    stop_low: float


@dataclass(frozen=True)
class _Signals:
    long_start: bool
    short_start: bool
    long_end: bool
    short_end: bool
    long_stop: bool
    short_stop: bool
    long_take_profit: bool
    short_take_profit: bool


class _SignalEngine:
    """Calculate the source zones and its stateful cross signals bar by bar."""

    def __init__(
        self,
        trend_length: int,
        stop_loss_multiplier_pct: float,
        reset_condition: str,
    ) -> None:
        self._length = trend_length
        self._stop_loss_multiplier_pct = stop_loss_multiplier_pct
        self._reset_condition = reset_condition
        self._highest = _RollingExtreme(trend_length, highest=True)
        self._lowest = _RollingExtreme(trend_length, highest=False)
        self._high_vwma = _RollingVwma(trend_length)
        self._low_vwma = _RollingVwma(trend_length)
        self._volume_vwma = _RollingVwma(trend_length)
        self._difference_sma = _RollingSma(trend_length)
        self._mid_ema = ExponentialMovingAverage(trend_length)
        self._filtered_mid_vwma = _RollingVwma(3)
        self._rsi = _PineRsi(trend_length)
        self._previous_purchase: float | None = None
        self._previous_exit: float | None = None
        self._previous_zones: _Zones | None = None
        self._long_available = False
        self._short_available = False
        self._long_take_profit_available = False
        self._short_take_profit_available = False

    def update(
        self,
        *,
        high: float,
        low: float,
        volume: float,
        purchase_source: float,
        exit_source: float,
    ) -> _Signals | None:
        highest = self._highest.update_value(high)
        lowest = self._lowest.update_value(low)
        average_volume = self._volume_vwma.update(volume, volume)
        if highest is None or lowest is None:
            return None
        mid_high = self._high_vwma.update(highest, volume)
        mid_low = self._low_vwma.update(lowest, volume)
        if mid_high is None or mid_low is None or average_volume in (None, 0.0):
            return None
        mid = (mid_high + mid_low) * 0.5
        self._mid_ema.update_raw(mid)
        difference = self._difference_sma.update_value(mid_high - mid_low)
        volume_difference = volume / average_volume
        filtered_mid = self._filtered_mid_vwma.update(
            float(self._mid_ema.value) * volume_difference,
            volume,
        )
        if difference is None or filtered_mid is None:
            return None
        rsi = self._rsi.update(filtered_mid)
        if rsi is None:
            return None
        addition = rsi * 0.01 * difference
        zone_high = float(self._mid_ema.value) + addition
        zone_low = float(self._mid_ema.value) - addition
        zones = _Zones(
            high=zone_high,
            low=zone_low,
            basis=(zone_high + zone_low) * 0.5,
            stop_high=zone_high * (1.0 + self._stop_loss_multiplier_pct * 0.01),
            stop_low=zone_low * (1.0 - self._stop_loss_multiplier_pct * 0.01),
        )
        signals = self._cross_signals(purchase_source, exit_source, zones)
        self._previous_purchase = purchase_source
        self._previous_exit = exit_source
        self._previous_zones = zones
        return signals

    def _cross_signals(
        self,
        purchase_source: float,
        exit_source: float,
        zones: _Zones,
    ) -> _Signals:
        if (
            self._previous_purchase is None
            or self._previous_exit is None
            or self._previous_zones is None
        ):
            return _Signals(False, False, False, False, False, False, False, False)
        previous_zones = self._previous_zones
        previous_purchase = self._previous_purchase
        previous_exit = self._previous_exit
        long_entry = crossunder(previous_purchase, previous_zones.low, purchase_source, zones.low)
        long_available_trigger = crossunder(
            previous_purchase,
            previous_zones.high,
            purchase_source,
            zones.high,
        )
        long_start = crossover(previous_purchase, previous_zones.low, purchase_source, zones.low) and self._long_available
        long_end = crossover(previous_exit, previous_zones.high, exit_source, zones.high)
        long_stop = crossunder(previous_exit, previous_zones.stop_low, exit_source, zones.stop_low)
        long_basis_up = crossover(previous_exit, previous_zones.basis, exit_source, zones.basis)
        long_take_profit = crossunder(previous_exit, previous_zones.basis, exit_source, zones.basis)

        short_entry = crossover(previous_purchase, previous_zones.high, purchase_source, zones.high)
        short_available_trigger = crossover(
            previous_purchase,
            previous_zones.low,
            purchase_source,
            zones.low,
        )
        short_start = crossunder(previous_purchase, previous_zones.high, purchase_source, zones.high) and self._short_available
        short_end = crossunder(previous_exit, previous_zones.low, exit_source, zones.low)
        short_stop = crossover(previous_exit, previous_zones.stop_high, exit_source, zones.stop_high)
        short_basis_down = crossunder(previous_exit, previous_zones.basis, exit_source, zones.basis)
        short_take_profit = crossover(previous_exit, previous_zones.basis, exit_source, zones.basis)

        reset_after_stop = self._reset_condition == "Stop Loss"
        reset_after_entry = self._reset_condition == "Entry"
        if long_available_trigger or (reset_after_stop and long_stop) or (
            reset_after_entry and long_entry
        ):
            self._long_available = True
        elif long_start:
            self._long_available = False
        if short_available_trigger or (reset_after_stop and short_stop) or (
            reset_after_entry and short_entry
        ):
            self._short_available = True
        elif short_start:
            self._short_available = False

        if long_basis_up:
            self._long_take_profit_available = True
        elif long_end:
            self._long_take_profit_available = False
        if short_basis_down:
            self._short_take_profit_available = True
        elif short_end:
            self._short_take_profit_available = False

        return _Signals(
            long_start=long_start,
            short_start=short_start,
            long_end=long_end,
            short_end=short_end,
            long_stop=long_stop,
            short_stop=short_stop,
            long_take_profit=long_take_profit and self._long_take_profit_available,
            short_take_profit=short_take_profit and self._short_take_profit_available,
        )


STRATEGY_SLUG = "yinyang-rsi-volume-trend"


class YinYangRsiVolumeTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_length: PositiveInt = 80
    purchase_source: str = "close"
    exit_source: str = "close"
    use_take_profit: bool = True
    use_stop_loss: bool = True
    stop_loss_multiplier_pct: PositiveFloat = 0.1
    reset_condition: str = "Entry"
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 11


class YinYangRsiVolumeTrend(Strategy):
    """Trade both sides of volume-weighted RSI zones using source cross rules.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source full-equity
    ``notional_fraction`` 1.0 maps to ``leverage x order_fraction`` = 1.0 inside the 1.0
    envelope, so entries are rejected while current equity is below initial capital). A
    reversal no longer sizes one order that includes the old position: it closes reduce-only
    first and opens the new side in ``on_position_closed`` once the account is flat with
    nothing pending. The source zone stop/take-profit/end exits are kept; the added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry, then latches until flat with
    nothing pending.
    """

    _SOURCES = {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: YinYangRsiVolumeTrendConfig) -> None:
        super().__init__(config)
        if config.purchase_source not in self._SOURCES or config.exit_source not in self._SOURCES:
            raise ValueError("purchase_source and exit_source must be supported price sources")
        if config.reset_condition not in {"Entry", "Stop Loss", "None"}:
            raise ValueError("reset_condition must be Entry, Stop Loss, or None")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if not 0.01 <= config.stop_loss_multiplier_pct <= 99.99:
            raise ValueError("stop_loss_multiplier_pct must be between 0.01 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._engine = _SignalEngine(
            int(config.trend_length),
            float(config.stop_loss_multiplier_pct),
            config.reset_condition,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        signals = self._advance(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        side = None
        closing = False
        if signals.long_start and not is_long:
            side = OrderSide.BUY
        elif signals.short_start and not is_short:
            side = OrderSide.SELL
        elif is_long and self._long_exit_enabled(signals):
            closing = True
        elif is_short and self._short_exit_enabled(signals):
            closing = True
        if in_position and (closing or side is not None):
            # Close reduce-only first; a new position opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar) -> _Signals | None:
        return self._engine.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            volume=bar.volume.as_double(),
            purchase_source=self._source(bar, self.config.purchase_source),
            exit_source=self._source(bar, self.config.exit_source),
        )

    def _long_exit_enabled(self, signals: _Signals) -> bool:
        return (
            signals.long_end
            or (self.config.use_stop_loss and signals.long_stop)
            or (self.config.use_take_profit and signals.long_take_profit)
        )

    def _short_exit_enabled(self, signals: _Signals) -> bool:
        return (
            signals.short_end
            or (self.config.use_stop_loss and signals.short_stop)
            or (self.config.use_take_profit and signals.short_take_profit)
        )

    @staticmethod
    def _source(bar: Bar, name: str) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        values = {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + close * 2.0) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        return values[name]

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._exit_pending = False
        self._deferred_entry = None
