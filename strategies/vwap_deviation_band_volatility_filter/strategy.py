from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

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


NANOSECONDS_PER_DAY = 86_400_000_000_000
VALID_EXIT_MODES = frozenset({"VWAP", "Deviation Band", "None"})


@dataclass(frozen=True)
class SignalState:
    """Calculated values for one completed bar."""

    vwap: float
    stdev: float
    atr: float | None
    entry_upper: float
    entry_lower: float
    target_upper_long: float
    target_lower_short: float
    bull_strength: float
    bear_strength: float


class SessionVwapAtr:
    """Calculate UTC-session VWAP deviation and Pine-compatible ATR."""

    def __init__(self, atr_period: int) -> None:
        self.atr_period = atr_period
        self.session_key: int | None = None
        self.sum_source_volume = 0.0
        self.sum_volume = 0.0
        self.sum_source_squared_volume = 0.0
        self.previous_close: float | None = None
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None

    def update(
        self,
        *,
        ts_event: int,
        high: float,
        low: float,
        close: float,
        volume: float,
        target_long_deviation: float,
        target_short_deviation: float,
    ) -> SignalState | None:
        """Consume a bar and return its values, or ``None`` for zero volume."""
        session_key = ts_event // NANOSECONDS_PER_DAY
        if self.session_key != session_key:
            self.session_key = session_key
            self.sum_source_volume = 0.0
            self.sum_volume = 0.0
            self.sum_source_squared_volume = 0.0

        source = (high + low + close) / 3.0
        self.sum_source_volume += source * volume
        self.sum_volume += volume
        self.sum_source_squared_volume += source * source * volume

        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) == self.atr_period:
                self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (
                self.atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        if self.sum_volume <= 0.0:
            return None
        vwap = self.sum_source_volume / self.sum_volume
        variance = self.sum_source_squared_volume / self.sum_volume - vwap * vwap
        stdev = sqrt(max(variance, 0.0))
        bar_range = high - low
        bull_strength = (close - low) / bar_range if bar_range > 0.0 else 0.0
        bear_strength = (high - close) / bar_range if bar_range > 0.0 else 0.0
        return SignalState(
            vwap=vwap,
            stdev=stdev,
            atr=self.atr,
            entry_upper=vwap + stdev * 2.0,
            entry_lower=vwap - stdev * 2.0,
            target_upper_long=vwap + stdev * target_long_deviation,
            target_lower_short=vwap - stdev * target_short_deviation,
            bull_strength=bull_strength,
            bear_strength=bear_strength,
        )


def entry_direction(
    *,
    open_price: float,
    close: float,
    state: SignalState,
    min_strength: float,
    allow_longs: bool,
    allow_shorts: bool,
) -> str | None:
    """Return the flat-position entry direction for a completed bar."""
    if state.atr is None or state.stdev * 2.0 < state.atr * 3.0:
        return None
    if (
        allow_longs
        and open_price < state.entry_lower < close
        and state.bull_strength >= min_strength
    ):
        return "long"
    if (
        allow_shorts
        and open_price > state.entry_upper > close
        and state.bear_strength >= min_strength
    ):
        return "short"
    return None


def exit_reason(
    *,
    is_long: bool,
    high: float,
    low: float,
    state: SignalState,
    stop_price: float | None,
    exit_mode: str,
    safety_exit: bool,
) -> str | None:
    """Return the first source exit trigger in stop, target, safety order."""
    if stop_price is not None:
        if is_long and low <= stop_price:
            return "stop"
        if not is_long and high >= stop_price:
            return "stop"
    if exit_mode == "VWAP":
        if is_long and high >= state.vwap:
            return "target"
        if not is_long and low <= state.vwap:
            return "target"
    elif exit_mode == "Deviation Band":
        if is_long and high >= state.target_upper_long:
            return "target"
        if not is_long and low <= state.target_lower_short:
            return "target"
    if safety_exit:
        return "safety"
    return None


STRATEGY_SLUG = "vwap-deviation-band-volatility-filter"


class VwapDeviationBandVolatilityFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the session VWAP deviation reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    stop_points: float = 20.0
    exit_mode_long: str = "VWAP"
    exit_mode_short: str = "VWAP"
    target_long_deviation: float = 2.0
    target_short_deviation: float = 2.0
    enable_safety_exit: bool = True
    num_opposing_bars: PositiveInt = 3
    allow_longs: bool = True
    allow_shorts: bool = True
    min_strength: float = 0.7
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 2000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0375325
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.045


class VwapDeviationBandVolatilityFilterStrategy(Strategy):
    """Trade one-minute reversals through UTC-session VWAP deviation bands.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source fixed 1.0 SOL quantity maps to
    ``order_fraction`` = 1.0 x 75.065 median SOLUSDT close / (2000 x 1)). Entries remain
    flat-only. The source signal-bar stop (``stop_points`` beyond the entry bar extreme) is
    kept and, after a restart without that state, rebuilt from the actual average entry;
    the added ``stop_loss_pct`` exit (not in the source) closes when a completed bar
    breaches the percentage from the actual average entry. Either stop cancels open orders
    and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: VwapDeviationBandVolatilityFilterConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if config.stop_points < 0.01:
            raise ValueError("stop_points must be at least 0.01")
        if not 0.0 <= config.min_strength <= 1.0:
            raise ValueError("min_strength must be between zero and one")
        if config.exit_mode_long not in VALID_EXIT_MODES:
            raise ValueError("exit_mode_long is invalid")
        if config.exit_mode_short not in VALID_EXIT_MODES:
            raise ValueError("exit_mode_short is invalid")

        self.instrument: Instrument | None = None
        self._calculator = SessionVwapAtr(config.atr_period)
        self._recent_bullish: deque[bool] = deque(maxlen=config.num_opposing_bars)
        self._recent_bearish: deque[bool] = deque(maxlen=config.num_opposing_bars)
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        state = self._calculator.update(
            ts_event=bar.ts_event,
            high=high,
            low=low,
            close=close,
            volume=bar.volume.as_double(),
            target_long_deviation=self.config.target_long_deviation,
            target_short_deviation=self.config.target_short_deviation,
        )
        self._recent_bullish.append(close > open_price)
        self._recent_bearish.append(close < open_price)
        if state is None or not submit_orders:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            self._restore_stop(is_long=is_long)
        if self._exit_pending or (in_position and self._stop_breached(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if is_long or is_short:
            opposing = self._recent_bearish if is_long else self._recent_bullish
            safety_exit = (
                self.config.enable_safety_exit
                and len(opposing) == self.config.num_opposing_bars
                and all(opposing)
            )
            reason = exit_reason(
                is_long=is_long,
                high=high,
                low=low,
                state=state,
                stop_price=self._long_stop if is_long else self._short_stop,
                exit_mode=self.config.exit_mode_long if is_long else self.config.exit_mode_short,
                safety_exit=safety_exit,
            )
            if reason is not None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        self._long_stop = None
        self._short_stop = None
        direction = entry_direction(
            open_price=open_price,
            close=close,
            state=state,
            min_strength=self.config.min_strength,
            allow_longs=self.config.allow_longs,
            allow_shorts=self.config.allow_shorts,
        )
        if direction == "long":
            self._long_stop = low - self.config.stop_points
            self._enter(OrderSide.BUY, close)
        elif direction == "short":
            self._short_stop = high + self.config.stop_points
            self._enter(OrderSide.SELL, close)

    def _restore_stop(self, *, is_long: bool) -> None:
        """Rebuild a missing source stop from the actual average entry (restart)."""
        if (self._long_stop if is_long else self._short_stop) is not None:
            return
        entry = self._entry_price()
        if entry is None:
            return
        if is_long:
            self._long_stop = entry - self.config.stop_points
        else:
            self._short_stop = entry + self.config.stop_points

    def _stop_breached(self, bar: Bar, *, is_long: bool) -> bool:
        """Source points stop or the added percent stop; a position without state exits."""
        stop = self._long_stop if is_long else self._short_stop
        if stop is None:
            return True
        if is_long and bar.low.as_double() <= stop:
            return True
        if not is_long and bar.high.as_double() >= stop:
            return True
        return self._stop_hit(bar, is_long=is_long)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._long_stop = None
        self._short_stop = None
        self._exit_pending = False
        self._deferred_entry = None
