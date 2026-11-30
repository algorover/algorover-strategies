from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import NamedTuple

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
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

STRATEGY_SLUG = "supertrend-rsi"


class _WilderRma:
    """Calculate Pine's RMA with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque()
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineAtr:
    """Calculate Pine ATR from true range and Wilder's RMA."""

    def __init__(self, period: int) -> None:
        self._rma = _WilderRma(period)
        self.previous_close: float | None = None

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
        return self._rma.update(true_range)

    def reset(self) -> None:
        self._rma.reset()
        self.previous_close = None


class _PineSupertrend:
    """Reproduce `ta.supertrend`, including its positive downtrend direction."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr = _PineAtr(atr_period)
        self.factor = factor
        self.previous_close: float | None = None
        self.lower_band: float | None = None
        self.upper_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        atr = self.atr.update(high, low, close)
        if atr is None:
            self.previous_close = close
            return None

        midpoint = (high + low) / 2.0
        lower_band = midpoint - self.factor * atr
        upper_band = midpoint + self.factor * atr
        previous_lower = self.lower_band
        previous_upper = self.upper_band
        previous_supertrend = self.supertrend

        if previous_lower is not None and self.previous_close is not None:
            if not (lower_band > previous_lower or self.previous_close < previous_lower):
                lower_band = previous_lower
        if previous_upper is not None and self.previous_close is not None:
            if not (upper_band < previous_upper or self.previous_close > previous_upper):
                upper_band = previous_upper

        if previous_supertrend is None or previous_upper is None:
            direction = 1
        elif previous_supertrend == previous_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.lower_band = lower_band
        self.upper_band = upper_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        self.previous_close = close
        return direction

    def reset(self) -> None:
        self.atr.reset()
        self.previous_close = None
        self.lower_band = None
        self.upper_band = None
        self.supertrend = None
        self.direction = None


class _PineRsi:
    """Calculate Pine RSI from Wilder averages of upward and downward changes."""

    def __init__(self, period: int) -> None:
        self.up = _WilderRma(period)
        self.down = _WilderRma(period)
        self.previous: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        average_up = self.up.update(max(change, 0.0))
        average_down = self.down.update(max(-change, 0.0))
        if average_up is None or average_down is None:
            return None
        if average_down == 0.0:
            return 100.0
        if average_up == 0.0:
            return 0.0
        relative_strength = average_up / average_down
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.up.reset()
        self.down.reset()
        self.previous = None


class _Signals(NamedTuple):
    """Signal result for one closed bar."""

    entry_long: bool
    exit_long: bool
    entry_short: bool
    exit_short: bool
    direction: int | None
    rsi: float | None


class _SignalState:
    """Combine Supertrend direction changes with source-equivalent RSI exits."""

    def __init__(
        self,
        atr_period: int,
        factor: float,
        rsi_period: int,
        exit_long_rsi: int,
        exit_short_rsi: int,
    ) -> None:
        self.supertrend = _PineSupertrend(atr_period, factor)
        self.rsi = _PineRsi(rsi_period)
        self.exit_long_rsi = exit_long_rsi
        self.exit_short_rsi = exit_short_rsi
        self.previous_direction: int | None = None

    def update(self, high: float, low: float, close: float, source: float) -> _Signals:
        """Return entry and exit flags plus current indicator values."""
        direction = self.supertrend.update(high, low, close)
        rsi = self.rsi.update(source)
        changed_up = (
            direction is not None
            and self.previous_direction is not None
            and direction > self.previous_direction
        )
        changed_down = (
            direction is not None
            and self.previous_direction is not None
            and direction < self.previous_direction
        )
        if direction is not None:
            self.previous_direction = direction
        return _Signals(
            entry_long=changed_down,
            exit_long=changed_up or (rsi is not None and rsi > self.exit_long_rsi),
            entry_short=changed_up,
            exit_short=changed_down or (rsi is not None and rsi < self.exit_short_rsi),
            direction=direction,
            rsi=rsi,
        )

    def reset(self) -> None:
        self.supertrend.reset()
        self.rsi.reset()
        self.previous_direction = None


def _bar_source(bar: Bar, source_name: str) -> float:
    """Return one Pine-compatible OHLC source value for a closed bar."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    sources = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close + close) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[source_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported RSI source: {source_name}") from exc


class SupertrendRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    factor: PositiveFloat = 3.0
    rsi_source: str = "close"
    rsi_period: PositiveInt = 14
    enable_long: bool = True
    enable_short: bool = False
    exit_long_rsi: PositiveInt = 72
    exit_short_rsi: PositiveInt = 28
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0007336


class SupertrendRsi(Strategy):
    """Trade Supertrend flips and close positions on RSI or opposite flips.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source fixed ``trade_quantity`` 1.0 HYPE is mapped to
    ``order_fraction`` 0.00061133 (1.0 x median daily HYPEUSDT close 61.133 over the
    benchmark window 2026-05-22..2026-08-20 / initial_capital 100000 at leverage 1). With
    ``enable_short`` on, an opposite entry closes reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar's
    low (high for shorts) breaches the percentage from the actual average entry price
    (rebuilt from the cache after a restart), then latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SupertrendRsiConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        self._signals = _SignalState(
            atr_period=config.atr_period,
            factor=config.factor,
            rsi_period=config.rsi_period,
            exit_long_rsi=config.exit_long_rsi,
            exit_short_rsi=config.exit_short_rsi,
        )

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
        signals = self._update(bar)
        # A deferred flip entry belongs to the bar that produced it only.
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
            is_long = is_short = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if signals.entry_long and self.config.enable_long:
            if not is_long:
                self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
            return
        if signals.entry_short and self.config.enable_short:
            if not is_short:
                self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)
            return
        if (is_long and signals.exit_long) or (is_short and signals.exit_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(self, bar: Bar) -> _Signals:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            source=_bar_source(bar, self.config.rsi_source),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _position_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._position_avg()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals.reset()
