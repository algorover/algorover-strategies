from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-signal-line-trend-following"


@dataclass(frozen=True)
class TradeSignal:
    """Describe a completed-bar entry and its fixed bracket prices."""

    side: str
    stop_price: float
    take_profit_price: float


class WilderAverage:
    """Calculate Pine-compatible RMA values after a full seed window."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
            return self.value
        self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineEma:
    """Calculate an EMA using the first finite value as Pine's seed."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return None
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class DslLinePair:
    """Maintain the two recursive discontinued signal lines."""

    def __init__(self, length: int, mode: int) -> None:
        self.length = length
        self.factor = mode / length
        self.values: deque[float] = deque(maxlen=length)
        self.up = 0.0
        self.down = 0.0

    def update(self, source: float | None) -> tuple[float, float]:
        if source is None:
            return self.up, self.down
        self.values.append(source)
        if len(self.values) < self.length:
            return self.up, self.down
        average = sum(self.values) / self.length
        if source > average:
            self.up += self.factor * (source - self.up)
        if source < average:
            self.down += self.factor * (source - self.down)
        return self.up, self.down


def evaluate_entry(
    *,
    opens: tuple[float, float, float],
    closes: tuple[float, float, float],
    dsl_up: float,
    dsl_down: float,
    upper_band: float,
    lower_band: float,
    up_signal: bool,
    down_signal: bool,
    risk_reward: float,
    flat: bool,
    entries_enabled: bool,
) -> TradeSignal | None:
    """Return the FMZ entry and bracket levels for the current completed bar."""
    if not flat or not entries_enabled:
        return None
    long_trend = upper_band > dsl_down and all(
        price > dsl_up for price in (*opens, *closes)
    )
    if long_trend and up_signal:
        risk = closes[0] - upper_band
        if risk > 0.0:
            return TradeSignal("LONG", upper_band, closes[0] + risk * risk_reward)

    short_trend = dsl_down < upper_band and all(
        price < lower_band for price in (*opens, *closes)
    )
    if short_trend and down_signal:
        risk = lower_band - closes[0]
        if risk > 0.0:
            return TradeSignal("SHORT", lower_band, closes[0] - risk * risk_reward)
    return None


class DynamicSignalLineModel:
    """Reproduce the completed-bar DSL, ATR, RSI, and ZLEMA flow from FMZ 473410."""

    def __init__(
        self,
        *,
        length: int,
        offset: int,
        band_width: float,
        risk_reward: float,
        beluga_length: int,
        dsl_mode: str,
    ) -> None:
        self.length = length
        self.offset = offset
        self.band_width = band_width
        self.risk_reward = risk_reward
        self.bars: deque[tuple[float, float, float, float]] = deque(
            maxlen=max(length + offset, 3),
        )
        self.true_range = WilderAverage(200)
        self.average_gain = WilderAverage(10)
        self.average_loss = WilderAverage(10)
        mode = 2 if dsl_mode == "Fast" else 1
        self.rsi_lines = DslLinePair(beluga_length, mode)
        self.oscillator_lines = DslLinePair(10, mode)
        self.zlema_sources: deque[float] = deque(maxlen=5)
        self.zlema = PineEma(10)
        self.previous_close: float | None = None
        self.previous_oscillator: float | None = None
        self.previous_level_up = 0.0
        self.previous_level_down = 0.0
        self.dsl_up = 0.0
        self.dsl_down = 0.0

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        flat: bool,
        entries_enabled: bool = True,
    ) -> TradeSignal | None:
        """Consume one completed bar and return at most one bracket entry."""
        previous_close = self.previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        atr = self.true_range.update(true_range)

        rsi: float | None = None
        if previous_close is not None:
            change = close - previous_close
            average_gain = self.average_gain.update(max(change, 0.0))
            average_loss = self.average_loss.update(max(-change, 0.0))
            if average_gain is not None and average_loss is not None:
                if average_loss == 0.0:
                    rsi = 100.0
                else:
                    rsi = 100.0 - 100.0 / (1.0 + average_gain / average_loss)
        self.previous_close = close

        self.bars.append((open_price, high, low, close))
        if len(self.bars) >= self.length + self.offset:
            bars = list(self.bars)
            threshold_window = bars[: self.length]
            threshold_up = max(item[1] for item in threshold_window)
            threshold_down = min(item[2] for item in threshold_window)
            average_close = sum(item[3] for item in bars[-self.length :]) / self.length
            if close > threshold_up:
                self.dsl_up = average_close
            if close < threshold_down:
                self.dsl_down = average_close

        rsi_up, rsi_down = self.rsi_lines.update(rsi)
        source = (rsi_up + rsi_down) / 2.0
        self.zlema_sources.append(source)
        ema_source = None
        if len(self.zlema_sources) == 5:
            ema_source = 2.0 * source - self.zlema_sources[0]
        oscillator = self.zlema.update(ema_source)
        level_up, level_down = self.oscillator_lines.update(oscillator)

        up_signal = False
        down_signal = False
        if oscillator is not None and self.previous_oscillator is not None:
            up_signal = (
                oscillator > level_down
                and self.previous_oscillator <= self.previous_level_down
                and oscillator < 55.0
            )
            down_signal = (
                oscillator < level_up
                and self.previous_oscillator >= self.previous_level_up
                and oscillator > 50.0
            )
        if oscillator is not None:
            self.previous_oscillator = oscillator
            self.previous_level_up = level_up
            self.previous_level_down = level_down

        if atr is None or len(self.bars) < 3:
            return None
        upper_band = self.dsl_up - atr * self.band_width
        lower_band = self.dsl_down + atr * self.band_width
        bars = list(self.bars)
        opens = (bars[-1][0], bars[-2][0], bars[-3][0])
        closes = (bars[-1][3], bars[-2][3], bars[-3][3])
        return evaluate_entry(
            opens=opens,
            closes=closes,
            dsl_up=self.dsl_up,
            dsl_down=self.dsl_down,
            upper_band=upper_band,
            lower_band=lower_band,
            up_signal=up_signal,
            down_signal=down_signal,
            risk_reward=self.risk_reward,
            flat=flat,
            entries_enabled=entries_enabled,
        )


class DynamicSignalLineTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 473410 configuration for one-hour completed bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    length: PositiveInt = 34
    offset: PositiveInt = 30
    band_width: PositiveFloat = 1.0
    risk_reward: PositiveFloat = 1.5
    beluga_length: PositiveInt = 10
    dsl_mode: str = "Fast"
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 2000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.321595
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.385914
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicSignalLineTrendFollowingStrategy(Strategy):
    """Enter only from flat and attach the FMZ close-derived stop and target.

    The bracket entry goes only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (the former fixed quantity maps to ``order_fraction``);
    the resting stop-market child remains the loss exit. A position left without any
    working protective order is closed: the exit latches (cancel open orders, keep closing
    reduce-only) until flat with nothing pending, and no entry is taken on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and unprotected-position
    exit latch.
    """

    def __init__(self, config: DynamicSignalLineTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.dsl_mode not in {"Fast", "Slow"}:
            raise ValueError("dsl_mode must be Fast or Slow")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.model = self._new_model()
        self._exit_pending = False

    def _new_model(self) -> DynamicSignalLineModel:
        """Return clean recursive indicator state for startup and resets."""
        return DynamicSignalLineModel(
            length=self.config.length,
            offset=self.config.offset,
            band_width=self.config.band_width,
            risk_reward=self.config.risk_reward,
            beluga_length=self.config.beluga_length,
            dsl_mode=self.config.dsl_mode,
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
        flat = self.portfolio.is_flat(self.config.instrument_id)
        signal = self.model.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            flat=flat,
            entries_enabled=allow_orders,
        )
        if not allow_orders:
            return
        in_position = not flat
        if self._exit_pending or (in_position and not self._has_pending_orders()):
            # A position without its bracket children is closed rather than held unprotected.
            if self._latch_exit(in_position):
                return
            flat = True
        if signal is not None and flat and not self._has_pending_orders():
            self._submit_bracket(signal, bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_bracket(self, signal: TradeSignal, price: float) -> None:
        """Submit a managed-size market entry with linked stop-market and limit children."""
        assert self.instrument is not None
        try:
            stop_price = self.instrument.make_price(signal.stop_price)
            take_profit_price = self.instrument.make_price(signal.take_profit_price)
        except ValueError:
            self.log.warning("Bracket price is outside instrument limits")
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if signal.side == "LONG" else OrderSide.SELL,
            quantity=quantity,
            sl_trigger_price=stop_price,
            tp_price=take_profit_price,
            tp_post_only=False,
        )

    def _quantity(self, price: float):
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.model = self._new_model()
        self._exit_pending = False
