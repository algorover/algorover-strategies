from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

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


STRATEGY_SLUG = "triple-ema-trend-following-strategy"


@dataclass(frozen=True)
class VolatilityStopState:
    """Persistent values produced by one Pine ``volStop`` update."""

    maximum: float
    minimum: float
    stop: float
    uptrend: bool


@dataclass(frozen=True)
class SignalState:
    """Return structure for recursive indicators after processing one bar."""

    previous_close: float
    ema_short: float
    ema_mid: float
    ema_long: float
    true_ranges: tuple[float, ...]
    atr: float | None
    volatility_stop: VolatilityStopState


def update_ema(previous: float | None, value: float, period: int) -> float:
    """Return the Pine-style EMA value, seeded from the first source value."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def update_atr(
    *,
    previous_atr: float | None,
    true_ranges: tuple[float, ...],
    true_range: float,
    period: int,
) -> tuple[tuple[float, ...], float | None]:
    """Return ``(seed_ranges, ATR)`` using Pine's Wilder smoothing rules."""
    if previous_atr is not None:
        atr = (previous_atr * (period - 1) + true_range) / period
        return true_ranges, atr
    seed_ranges = (*true_ranges, true_range)
    if len(seed_ranges) < period:
        return seed_ranges, None
    atr = sum(seed_ranges[-period:]) / period
    return (), atr


def update_volatility_stop(
    *,
    source: float,
    atr_margin: float,
    previous: VolatilityStopState | None,
) -> VolatilityStopState:
    """Return the recursive volatility stop while preserving Pine branch order."""
    if previous is None:
        maximum = source
        minimum = source
        stop = max(0.0, maximum - atr_margin)
        return VolatilityStopState(maximum, minimum, stop, source - stop >= 0.0)

    maximum = max(previous.maximum, source)
    minimum = min(previous.minimum, source)
    stop = (
        max(previous.stop, maximum - atr_margin)
        if previous.uptrend
        else min(previous.stop, minimum + atr_margin)
    )
    uptrend = source - stop >= 0.0
    if uptrend != previous.uptrend:
        maximum = source
        minimum = source
        stop = source - atr_margin if uptrend else source + atr_margin
    return VolatilityStopState(maximum, minimum, stop, uptrend)


def triple_crossover(
    *,
    previous_close: float | None,
    close: float,
    previous_emas: tuple[float | None, float | None, float | None],
    current_emas: tuple[float, float, float],
) -> bool:
    """Return true only when close crosses above all three EMAs on one bar."""
    if previous_close is None or any(value is None for value in previous_emas):
        return False
    return all(
        previous_close <= previous and close > current
        for previous, current in zip(previous_emas, current_emas)
        if previous is not None
    )


def crossed_under(
    *,
    previous_close: float | None,
    close: float,
    previous_stop: float | None,
    stop: float,
) -> bool:
    """Return the Pine ``crossunder(close, stop)`` result."""
    if previous_close is None or previous_stop is None:
        return False
    return previous_close >= previous_stop and close < stop


class TripleEmaTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only FMZ strategy 435972."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_period: PositiveInt = 7
    ema_mid_period: PositiveInt = 12
    ema_long_period: PositiveInt = 21
    take_profit_pct: PositiveFloat = 4.0
    atr_period: PositiveInt = 20
    atr_multiplier: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074


class TripleEmaTrendFollowingStrategy(Strategy):
    """Enter long on a triple EMA crossover and apply the source exits.

    Strategy Refactor V3 (2026-09-26): the source fixed 1-unit order maps to a managed
    capital fraction (1 HYPE x median daily close 61.133 / initial capital 10000 at
    leverage 1) sized through the shared decision with the Runtime exposure snapshot.
    The source take-profit and volatility-stop exits are kept; the added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar low breaches
    the percentage below the actual average entry, then latches until flat with nothing
    pending.
    """

    def __init__(self, config: TripleEmaTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state: SignalState | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        enter_long, exit_stop = self._update_signal(bar)
        iid = self.config.instrument_id
        in_position = self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid)
        if self._exit_pending or (in_position and self._stop_hit(bar, is_long=True)):
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position:
            entry_price = self._entry_price()
            take_profit = entry_price is not None and bar.close.as_double() > entry_price * (
                1.0 + float(self.config.take_profit_pct) / 100.0
            )
            if take_profit or exit_stop:
                self.cancel_all_orders(iid)
                self.close_all_positions(iid, reduce_only=True)
            return

        if enter_long and not self._has_pending():
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> tuple[bool, bool]:
        """Update all recursive values and return ``(enter_long, exit_stop)``."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous = self._state
        previous_close = previous.previous_close if previous is not None else None
        previous_emas = (
            previous.ema_short if previous is not None else None,
            previous.ema_mid if previous is not None else None,
            previous.ema_long if previous is not None else None,
        )
        current_emas = (
            update_ema(previous_emas[0], close, int(self.config.ema_short_period)),
            update_ema(previous_emas[1], close, int(self.config.ema_mid_period)),
            update_ema(previous_emas[2], close, int(self.config.ema_long_period)),
        )
        true_range = (
            high - low
            if previous_close is None
            else max(high - low, abs(high - previous_close), abs(low - previous_close))
        )
        true_ranges, atr = update_atr(
            previous_atr=previous.atr if previous is not None else None,
            true_ranges=previous.true_ranges if previous is not None else (),
            true_range=true_range,
            period=int(self.config.atr_period),
        )
        atr_margin = (
            true_range
            if atr is None
            else atr * float(self.config.atr_multiplier)
        )
        previous_stop = previous.volatility_stop if previous is not None else None
        volatility_stop = update_volatility_stop(
            source=close,
            atr_margin=atr_margin,
            previous=previous_stop,
        )
        enter_long = triple_crossover(
            previous_close=previous_close,
            close=close,
            previous_emas=previous_emas,
            current_emas=current_emas,
        )
        exit_stop = crossed_under(
            previous_close=previous_close,
            close=close,
            previous_stop=previous_stop.stop if previous_stop is not None else None,
            stop=volatility_stop.stop,
        )
        self._state = SignalState(
            previous_close=close,
            ema_short=current_emas[0],
            ema_mid=current_emas[1],
            ema_long=current_emas[2],
            true_ranges=true_ranges,
            atr=atr,
            volatility_stop=volatility_stop,
        )
        return enter_long, exit_stop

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._state = None
        self._exit_pending = False
        self._deferred_entry = None
