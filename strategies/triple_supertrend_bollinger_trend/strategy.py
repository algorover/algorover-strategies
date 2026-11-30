from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-supertrend-bollinger-trend-fe128024"


class _RollingPopulationStats:
    """Maintain Pine-compatible population mean and standard deviation."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0
        self._sum_squares = 0.0

    def update(self, value: float) -> tuple[float, float] | None:
        self._values.append(value)
        self._sum += value
        self._sum_squares += value * value
        if len(self._values) > self.period:
            removed = self._values.popleft()
            self._sum -= removed
            self._sum_squares -= removed * removed
        if len(self._values) < self.period:
            return None

        mean = self._sum / self.period
        variance = max(0.0, self._sum_squares / self.period - mean * mean)
        return mean, sqrt(variance)

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0
        self._sum_squares = 0.0


class _PineAtr:
    """Reproduce the Wilder ATR used by Pine's ta.supertrend."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self._seed_values: deque[float] = deque()
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close

        if self.value is None:
            self._seed_values.append(true_range)
            if len(self._seed_values) == self.period:
                self.value = sum(self._seed_values) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._seed_values.clear()
        self.value = None


class _PineSupertrend:
    """Track one Pine v5 ta.supertrend line and its signed direction."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr = _PineAtr(atr_period)
        self.factor = factor
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> int:
        atr_was_ready = self.atr.value is not None
        atr = self.atr.update(high, low, close)
        if atr is None:
            self.previous_close = close
            return self.direction

        midpoint = (high + low) / 2.0
        raw_upper = midpoint + self.factor * atr
        raw_lower = midpoint - self.factor * atr
        previous_upper = self.upper_band if self.upper_band is not None else raw_upper
        previous_lower = self.lower_band if self.lower_band is not None else raw_lower

        if raw_lower > previous_lower or (
            self.previous_close is not None and self.previous_close < previous_lower
        ):
            self.lower_band = raw_lower
        else:
            self.lower_band = previous_lower
        if raw_upper < previous_upper or (
            self.previous_close is not None and self.previous_close > previous_upper
        ):
            self.upper_band = raw_upper
        else:
            self.upper_band = previous_upper

        if not atr_was_ready or self.supertrend is None:
            self.direction = 1
        elif self.supertrend == previous_upper:
            self.direction = -1 if close > self.upper_band else 1
        else:
            self.direction = 1 if close < self.lower_band else -1
        self.supertrend = self.lower_band if self.direction < 0 else self.upper_band
        self.previous_close = close
        return self.direction

    def reset(self) -> None:
        self.atr.reset()
        self.previous_close = None
        self.upper_band = None
        self.lower_band = None
        self.supertrend = None
        self.direction = 1


@dataclass(frozen=True)
class _Signals:
    """Represent entry and exit decisions produced by one closed bar."""

    long_entry: bool
    long_exit: bool
    short_entry: bool
    short_exit: bool


class _SignalState:
    """Combine Bollinger breakout and three Supertrend confirmations."""

    def __init__(
        self,
        bollinger_period: int,
        bollinger_multiplier: float,
        atr_periods: tuple[int, int, int],
        factors: tuple[float, float, float],
    ) -> None:
        self.bollinger = _RollingPopulationStats(bollinger_period)
        self.bollinger_multiplier = bollinger_multiplier
        self.supertrends = tuple(
            _PineSupertrend(period, factor)
            for period, factor in zip(atr_periods, factors, strict=True)
        )

    def update(self, high: float, low: float, close: float) -> _Signals:
        stats = self.bollinger.update(close)
        directions = tuple(state.update(high, low, close) for state in self.supertrends)
        all_up = all(direction < 0 for direction in directions)
        all_down = all(direction > 0 for direction in directions)
        if stats is None:
            return _Signals(False, not all_up, False, not all_down)

        basis, deviation = stats
        upper = basis + self.bollinger_multiplier * deviation
        lower = basis - self.bollinger_multiplier * deviation
        return _Signals(
            long_entry=close > upper and all_up,
            long_exit=not all_up,
            short_entry=close < lower and all_down,
            short_exit=not all_down,
        )

    def reset(self) -> None:
        self.bollinger.reset()
        for state in self.supertrends:
            state.reset()


class TripleSupertrendBollingerTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bollinger_period: PositiveInt = 20
    bollinger_multiplier: PositiveFloat = 2.0
    atr_period_1: PositiveInt = 10
    factor_1: PositiveFloat = 3.0
    atr_period_2: PositiveInt = 10
    factor_2: PositiveFloat = 4.0
    atr_period_3: PositiveInt = 10
    factor_3: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class TripleSupertrendBollingerTrend(Strategy):
    """Trade Bollinger breakouts confirmed by three Supertrend directions.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    The legacy fixed ``trade_quantity`` of 1 BTC maps to leverage 1 x order_fraction
    0.6392 of the 100000 initial capital (median BTCUSDT daily close 63924.6 over
    2026-05-22..2026-08-20).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: TripleSupertrendBollingerTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            bollinger_period=config.bollinger_period,
            bollinger_multiplier=config.bollinger_multiplier,
            atr_periods=(config.atr_period_1, config.atr_period_2, config.atr_period_3),
            factors=(config.factor_1, config.factor_2, config.factor_3),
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
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._update(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if signals.long_entry and not is_long:
            entry = (OrderSide.BUY, close)
        elif signals.short_entry and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            if (is_long and signals.long_exit) or (is_short and signals.short_exit):
                self._close_position()
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self._close_position()
            return
        self._open(*entry)

    def _update(self, bar: Bar) -> _Signals:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
