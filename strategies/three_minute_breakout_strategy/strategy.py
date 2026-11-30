from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "three-minute-breakout-strategy"


@dataclass(frozen=True)
class PriceBar:
    """A compact completed-bar value used by the signal state machine."""

    open: float
    high: float
    low: float
    close: float


class EmaState:
    """Calculate a Pine-compatible EMA seeded by a simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value

        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class RsiState:
    """Calculate Wilder RSI from completed close values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self.average_gain = sum(self._gains) / self.period
            self.average_loss = sum(self._losses) / self.period
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period

        if self.average_loss == 0.0:
            self.value = 100.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._gains.clear()
        self._losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = None


class ThreeMinuteAggregator:
    """Aggregate aligned one-minute completed bars into complete three-minute bars.

    A window is emitted only when three consecutive, unique one-minute bars close
    inside it. Duplicate and out-of-order bars are ignored; a window with a gap is
    dropped instead of being synthesised from the bars that did arrive.
    """

    MINUTE_NS = 60_000_000_000
    INTERVAL_NS = 3 * MINUTE_NS

    def __init__(self) -> None:
        self._bucket: int | None = None
        self._bars: list[PriceBar] = []
        self._broken = False
        self._last_ts_event: int | None = None

    def is_stale(self, ts_event: int) -> bool:
        """Return whether this bar repeats or precedes the latest accepted bar."""
        return self._last_ts_event is not None and ts_event <= self._last_ts_event

    def update(self, bar: PriceBar, ts_event: int) -> PriceBar | None:
        if self.is_stale(ts_event):
            return None

        bucket = (ts_event - 1) // self.INTERVAL_NS
        if bucket != self._bucket:
            # The previous window never closed, so it is incomplete.
            self._bucket = bucket
            self._bars = []
            self._broken = False

        expected = (
            self._last_ts_event + self.MINUTE_NS
            if self._bars
            else bucket * self.INTERVAL_NS + self.MINUTE_NS
        )
        if ts_event != expected:
            self._broken = True
        self._last_ts_event = ts_event
        self._bars.append(bar)

        if ts_event % self.INTERVAL_NS != 0:
            return None
        completed = None if self._broken or len(self._bars) != 3 else self._combine()
        self._bucket = None
        self._bars = []
        self._broken = False
        return completed

    def _combine(self) -> PriceBar:
        """Return the OHLC aggregate for the current non-empty bucket."""
        return PriceBar(
            open=self._bars[0].open,
            high=max(bar.high for bar in self._bars),
            low=min(bar.low for bar in self._bars),
            close=self._bars[-1].close,
        )

    def reset(self) -> None:
        self._bucket = None
        self._bars.clear()
        self._broken = False
        self._last_ts_event = None


class BreakoutLevels:
    """Track confirmed three-minute peaks and consecutive bearish dips."""

    def __init__(self, minimum_down_bars: int) -> None:
        self.minimum_down_bars = minimum_down_bars
        self.history: deque[tuple[PriceBar, float]] = deque(maxlen=5)
        self.peak_level: float | None = None
        self.dip_level: float | None = None
        self.in_dip_sequence = False
        self.down_lows: list[float] = []

    def update(self, bar: PriceBar, ema: float) -> None:
        self.history.append((bar, ema))
        peak_confirmed = False
        if len(self.history) == 5:
            values = list(self.history)
            candidate, candidate_ema = values[2]
            peak_confirmed = candidate.close > candidate_ema and all(
                candidate.high > values[index][0].high for index in (0, 1, 3, 4)
            )
            if peak_confirmed:
                self.peak_level = candidate.high
                self.in_dip_sequence = False
                self.down_lows.clear()

        if peak_confirmed:
            return
        if bar.close <= ema and self.peak_level is not None:
            if not self.in_dip_sequence:
                self.in_dip_sequence = True
                self.down_lows = [bar.low] if bar.close < bar.open else []
            elif bar.close < bar.open:
                self.down_lows.append(bar.low)
            else:
                self.down_lows.clear()

            if len(self.down_lows) >= self.minimum_down_bars:
                self.dip_level = min(self.down_lows)
            return

        self.in_dip_sequence = False

    def reset(self) -> None:
        self.history.clear()
        self.peak_level = None
        self.dip_level = None
        self.in_dip_sequence = False
        self.down_lows.clear()


def entry_signal(
    bar: PriceBar,
    peak_level: float | None,
    dip_level: float | None,
    ema: float | None,
    previous_ema: float | None,
    rsi: float | None,
    previous_rsi: float | None,
    rsi_signal: float | None,
) -> bool:
    """Return whether all strict source entry conditions are satisfied."""
    if None in (peak_level, dip_level, ema, previous_ema, rsi, previous_rsi, rsi_signal):
        return False
    return bool(
        bar.close > bar.open
        and bar.close > peak_level
        and ema > previous_ema
        and rsi > rsi_signal
        and rsi > previous_rsi
    )


class ThreeMinuteBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the multi-timeframe RSI breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_3m_period: PositiveInt = 60
    ema_1m_period: PositiveInt = 180
    rsi_period: PositiveInt = 14
    rsi_signal_period: PositiveInt = 9
    dip_min_down_bars: PositiveInt = 3
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00076


class ThreeMinuteBreakoutStrategy(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 488529."""

    def __init__(self, config: ThreeMinuteBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.aggregator = ThreeMinuteAggregator()
        self.ema_3m = EmaState(config.ema_3m_period)
        self.ema_1m = EmaState(config.ema_1m_period)
        self.rsi = RsiState(config.rsi_period)
        self.rsi_signal = EmaState(config.rsi_signal_period)
        self.levels = BreakoutLevels(config.dip_min_down_bars)
        self.previous_ema_1m: float | None = None
        self.previous_rsi: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_indicators(bar)
        in_trade = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = in_trade or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(in_position):
            return
        if in_position and (
            not in_trade
            or self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=True)
        ):
            # Unexpected short, missing strategy record, or percent stop from the actual fill.
            self._latch_exit(True)
            return
        close = bar.close.as_double()
        if signal and not in_trade and not self._has_pending_orders():
            self._submit_entry(close)
        elif (
            in_trade
            and self.levels.dip_level is not None
            and close < self.levels.dip_level
        ):
            self._latch_exit(True)

    def _update_indicators(self, bar: Bar) -> bool:
        price_bar = PriceBar(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if self.aggregator.is_stale(bar.ts_event):
            self.log.warning(
                f"Ignoring duplicate or out-of-order bar at ts_event={bar.ts_event}"
            )
            return False
        completed_3m = self.aggregator.update(price_bar, bar.ts_event)
        if completed_3m is not None:
            ema_3m = self.ema_3m.update(completed_3m.close)
            if ema_3m is not None:
                self.levels.update(completed_3m, ema_3m)

        old_ema = self.ema_1m.value
        current_ema = self.ema_1m.update(price_bar.close)
        old_rsi = self.rsi.value
        current_rsi = self.rsi.update(price_bar.close)
        current_rsi_signal = (
            self.rsi_signal.update(current_rsi) if current_rsi is not None else None
        )
        self.previous_ema_1m = old_ema
        self.previous_rsi = old_rsi
        return entry_signal(
            price_bar,
            self.levels.peak_level,
            self.levels.dip_level,
            current_ema,
            old_ema,
            current_rsi,
            old_rsi,
            current_rsi_signal,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
        """
        self._exit_pending = True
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.aggregator.reset()
        self.ema_3m.reset()
        self.ema_1m.reset()
        self.rsi.reset()
        self.rsi_signal.reset()
        self.levels.reset()
        self.previous_ema_1m = None
        self.previous_rsi = None
