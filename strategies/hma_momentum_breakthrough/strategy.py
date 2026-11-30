from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
import math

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hma-momentum-breakthrough"


def pine_round(value: float) -> int:
    """Round a non-negative length with Pine v3 half-up semantics."""
    if value < 0.0:
        raise ValueError("Length values must be non-negative")
    return math.floor(value + 0.5)


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a Pine-compatible WMA, or None before the window is complete."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return the source WMA-built HMA for the latest value."""
    if length < 1:
        raise ValueError("HMA length must be positive")
    half_length = max(1, pine_round(length / 2.0))
    root_length = max(1, pine_round(math.sqrt(length)))
    if len(values) < length + root_length - 1:
        return None
    differences: list[float] = []
    first_end = len(values) - root_length + 1
    for end in range(first_end, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        assert half is not None and full is not None
        differences.append(2.0 * half - full)
    return weighted_moving_average(differences, root_length)


@dataclass(frozen=True)
class HmaDecision:
    """Describe one completed bar as trend and optional entry direction."""

    trend: str | None
    entry: str | None


class HmaMomentumSignal:
    """Translate daily bars into the lagged HMA decisions from FMZ 437653."""

    def __init__(self, *, hma_length: int, daily_threshold: float = 0.001) -> None:
        if hma_length < 1:
            raise ValueError("hma_length must be positive")
        self.hma_length = hma_length
        self.daily_threshold = daily_threshold
        capacity = hma_length + pine_round(math.sqrt(hma_length)) + 4
        self.sources: deque[float] = deque(maxlen=capacity)
        self.hma_values: deque[float] = deque(maxlen=4)

    def update(self, *, source: float, close: float) -> HmaDecision:
        """Return HmaDecision(trend, entry) for one completed source bar."""
        self.sources.append(source)
        source_values = list(self.sources)
        if len(source_values) < 2:
            return HmaDecision(None, None)

        # Pine assigns p=price[1], so the current source bar is excluded from HMA.
        current_hma = hull_moving_average(source_values[:-1], self.hma_length)
        if current_hma is None:
            return HmaDecision(None, None)
        self.hma_values.append(current_hma)
        if len(self.hma_values) < 4 or len(source_values) < 3:
            return HmaDecision(None, None)

        hma_values = list(self.hma_values)
        rising = all(newer > older for older, newer in zip(hma_values, hma_values[1:]))
        falling = all(newer < older for older, newer in zip(hma_values, hma_values[1:]))
        trend = "UP" if rising else "DOWN" if falling else None

        previous_source = source_values[-2]
        older_source = source_values[-3]
        daily_change = 0.0 if older_source == 0.0 else (previous_source - older_source) / older_source
        entry = None
        if rising and daily_change > self.daily_threshold and close > current_hma:
            entry = "LONG"
        elif falling and daily_change < self.daily_threshold and close < current_hma:
            entry = "SHORT"
        return HmaDecision(trend, entry)


def source_price(bar: Bar, name: str) -> float:
    """Return one price source supported by the original FMZ input."""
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
        "hlcc4": (high + low + close * 2.0) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class HmaMomentumBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Execution configuration for the FMZ 437653 daily-bar strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    hma_length: PositiveInt = 5
    stop_loss_usd: PositiveFloat = 10000.0
    take_profit_usd: PositiveFloat = 500.0
    stop_loss_pct: PositiveFloat = 15.0
    source: str = "ohlc4"
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class HmaMomentumBreakthrough(Strategy):
    """Trade daily HMA momentum and preserve the source's strict PnL exits.

    Managed runtime contract (Strategy Refactor V3): every opening is sized by the
    shared capital-fraction decision against the Runtime exposure snapshot (legacy
    fixed 1 BTC mapped to ``order_fraction``). An opposite regime closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders (the source flipped with one
    doubled order). The source unrealized-PnL exits are kept: close when unrealized
    PnL is below ``-stop_loss_usd`` or above ``take_profit_usd``. The added
    ``stop_loss_pct`` loss exit closes when a completed bar breaches the percentage
    from the actual average entry price. Loss exits latch (cancel open orders, keep
    closing reduce-only) until actually flat with nothing pending; no entry is taken
    on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    positive stop_loss_usd magnitude, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HmaMomentumBreakthroughConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.stop_loss_usd < 1.0:
            raise ValueError("stop_loss_usd must be >= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.source not in {"ohlc4", "high", "low", "open", "hl2", "hlc3", "hlcc4", "close"}:
            raise ValueError(f"Unsupported price source: {config.source}")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def _new_signal(self) -> HmaMomentumSignal:
        """Return clean indicator state for startup and engine resets."""
        return HmaMomentumSignal(hma_length=self.config.hma_length)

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
        close = bar.close.as_double()
        decision = self.signal.update(
            source=source_price(bar, self.config.source),
            close=close,
        )
        if not allow_orders:
            return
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
            is_long = is_short = False
        if self._has_pending_orders():
            return

        unrealized_pnl = self._unrealized_pnl(close)
        pnl_exit = (
            unrealized_pnl is not None
            and (unrealized_pnl < -self.config.stop_loss_usd or unrealized_pnl > self.config.take_profit_usd)
        )
        trend_exit = (is_long and decision.trend == "DOWN") or (is_short and decision.trend == "UP")
        if pnl_exit and (is_long or is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if trend_exit and decision.entry is not None:
            self._stage(decision.entry, close, is_long=is_long, is_short=is_short)
            return
        if trend_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if decision.entry is not None:
            self._stage(decision.entry, close, is_long=is_long, is_short=is_short)

    def _stage(self, side: str, price: float, *, is_long: bool, is_short: bool) -> None:
        """Open without pyramiding; reverse by closing first and opening once flat."""
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _unrealized_pnl(self, close: float) -> float | None:
        """Return aggregate linear-contract unrealized PnL, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        total = 0.0
        for position in positions:
            direction = 1.0 if position.is_long else -1.0
            total += direction * (close - position.avg_px_open) * position.quantity.as_double()
        return total

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: str, price: float) -> bool:
        """Submit one managed-size opening order from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
                quantity=quantity,
            ),
        )
        return True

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
