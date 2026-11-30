from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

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


NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class VwapLevels:
    """VWAP values available after consuming one completed bar."""

    open_anchor: float
    year_high_anchor: float
    year_low_anchor: float
    high_volume_anchor: float
    new_high_volume_anchor: bool


class AnchoredVwapState:
    """Maintain the four cumulative VWAP anchors used by the FMZ source."""

    def __init__(self, volume_sma_period: int, volume_threshold: float) -> None:
        self.volume_sma_period = volume_sma_period
        self.volume_threshold = volume_threshold
        self._volumes: deque[float] = deque(maxlen=volume_sma_period)
        self._previous_year: int | None = None
        self._year_high: float | None = None
        self._year_low: float | None = None
        self._highest_volume = 0.0
        self._cum_volume_open = 0.0
        self._cum_price_volume_open = 0.0
        self._cum_volume_high = 0.0
        self._cum_price_volume_high = 0.0
        self._cum_volume_low = 0.0
        self._cum_price_volume_low = 0.0
        self._cum_volume_high_volume = 0.0
        self._cum_price_volume_high_volume = 0.0

    def update(
        self,
        *,
        year: int,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> VwapLevels:
        """Consume a completed bar and return all post-update VWAP levels."""
        if self._previous_year is not None and year != self._previous_year:
            self._year_high = high
            self._year_low = low
        self._previous_year = year
        self._year_high = high if self._year_high is None else max(self._year_high, high)
        self._year_low = low if self._year_low is None else min(self._year_low, low)

        self._cum_volume_open += volume
        self._cum_price_volume_open += close * volume

        if high == self._year_high:
            self._cum_volume_high = 0.0
            self._cum_price_volume_high = 0.0
        self._cum_volume_high += volume
        self._cum_price_volume_high += close * volume

        if low == self._year_low:
            self._cum_volume_low = 0.0
            self._cum_price_volume_low = 0.0
        self._cum_volume_low += volume
        self._cum_price_volume_low += close * volume

        self._volumes.append(volume)
        average_volume = (
            sum(self._volumes) / self.volume_sma_period
            if len(self._volumes) == self.volume_sma_period
            else None
        )
        new_high_volume_anchor = bool(
            average_volume is not None
            and volume > self._highest_volume
            and volume > self.volume_threshold * average_volume
        )
        if new_high_volume_anchor:
            self._highest_volume = volume
            self._cum_volume_high_volume = 0.0
            self._cum_price_volume_high_volume = 0.0
        self._cum_volume_high_volume += volume
        self._cum_price_volume_high_volume += close * volume

        return VwapLevels(
            open_anchor=self._cum_price_volume_open / self._cum_volume_open,
            year_high_anchor=self._cum_price_volume_high / self._cum_volume_high,
            year_low_anchor=self._cum_price_volume_low / self._cum_volume_low,
            high_volume_anchor=(
                self._cum_price_volume_high_volume / self._cum_volume_high_volume
            ),
            new_high_volume_anchor=new_high_volume_anchor,
        )


class WilderRsi:
    """Incrementally calculate Pine-compatible Wilder RSI values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._gains: deque[float] = deque(maxlen=period)
        self._losses: deque[float] = deque(maxlen=period)
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one close and return RSI once enough deltas exist."""
        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = ((self._average_gain * (self.period - 1)) + gain) / self.period
            self._average_loss = ((self._average_loss * (self.period - 1)) + loss) / self.period
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - (100.0 / (1.0 + relative_strength))


def entry_signals(
    *,
    previous_close: float | None,
    open_price: float,
    high: float,
    low: float,
    close: float,
    levels: VwapLevels,
) -> tuple[str, ...]:
    """Return source-ordered entry directions for one completed bar."""
    if previous_close is None:
        return ()
    signals: list[str] = []
    for level in (
        levels.open_anchor,
        levels.year_high_anchor,
        levels.year_low_anchor,
        levels.high_volume_anchor,
    ):
        gap_up_opposite = open_price > previous_close and open_price < level < previous_close
        gap_down_opposite = open_price < previous_close and open_price > level > previous_close
        if gap_up_opposite or gap_down_opposite:
            continue
        if close > level and low < level:
            signals.append("long")
        if close < level and high > level:
            signals.append("short")
    return tuple(signals)


def decide_actions(
    *,
    signals: tuple[str, ...],
    rsi: float | None,
    long_exit_rsi: float,
    short_exit_rsi: float,
    is_long: bool,
    is_short: bool,
) -> tuple[str, ...]:
    """Return ordered net-position actions for the completed signal bar.

    The last source-ordered entry determines the requested net direction. This
    represents Pine's sequential entry calls while retaining its default
    single-position lifecycle.
    """
    if is_long and rsi is not None and rsi > long_exit_rsi:
        return ("exit",)
    if is_short and rsi is not None and rsi < short_exit_rsi:
        return ("exit",)
    if not signals:
        return ()
    requested_side = signals[-1]
    if requested_side == "long":
        if is_long:
            return ()
        return ("exit", "enter_long") if is_short else ("enter_long",)
    if is_short:
        return ()
    return ("exit", "enter_short") if is_long else ("enter_short",)


class AnchoredVwapVolumeAnomalyStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the anchored VWAP volume anomaly strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    volume_sma_period: PositiveInt = 20
    volume_threshold: PositiveFloat = 2.0
    displacement_percentage: PositiveFloat = 0.01
    rsi_period: PositiveInt = 14
    long_exit_rsi: PositiveFloat = 70.0
    short_exit_rsi: PositiveFloat = 30.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    start_time_ns: int = 1_779_148_800_000_000_000
    warmup_days: PositiveInt = 140


class AnchoredVwapVolumeAnomalyStrategy(Strategy):
    """Trade touches of four cumulative VWAP levels and exit with RSI."""

    def __init__(self, config: AnchoredVwapVolumeAnomalyStrategyConfig) -> None:
        super().__init__(config)
        if config.short_exit_rsi >= config.long_exit_rsi:
            raise ValueError("short_exit_rsi must be less than long_exit_rsi")
        self.instrument: Instrument | None = None
        self._vwap = AnchoredVwapState(config.volume_sma_period, config.volume_threshold)
        self._rsi = WilderRsi(config.rsi_period)
        self._previous_close: float | None = None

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
            self._process_bar(data, submit_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, submit_orders=True)

    def _process_bar(self, bar: Bar, *, submit_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        year = datetime.fromtimestamp(
            bar.ts_event / NANOSECONDS_PER_SECOND,
            tz=timezone.utc,
        ).year
        levels = self._vwap.update(year=year, high=high, low=low, close=close, volume=volume)
        rsi = self._rsi.update(close)
        signals = entry_signals(
            previous_close=self._previous_close,
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            levels=levels,
        )
        self._previous_close = close
        if not submit_orders or bar.ts_event <= self.config.start_time_ns:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        actions = decide_actions(
            signals=signals,
            rsi=rsi,
            long_exit_rsi=self.config.long_exit_rsi,
            short_exit_rsi=self.config.short_exit_rsi,
            is_long=self.portfolio.is_net_long(self.config.instrument_id),
            is_short=self.portfolio.is_net_short(self.config.instrument_id),
        )
        for action in actions:
            if action == "exit":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif action == "enter_long":
                self._enter(OrderSide.BUY, bar.close.as_double())
            elif action == "enter_short":
                self._enter(OrderSide.SELL, bar.close.as_double())

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="anchored_vwap_volume_anomaly", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="anchored_vwap_volume_anomaly", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))
