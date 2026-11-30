from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-closing-turtle-hybrid"


@dataclass(frozen=True)
class SignalStep:
    """Return one FMZ signal step and the next bounded counters."""

    slowdown: bool
    reenter: bool
    sculp: bool
    reenter_count: int
    sculp_count: int
    entry_sides: tuple[str, ...]


def _next_counter(active: bool, count: int, delay: int) -> int:
    """Move a persistent PineScript counter one step toward its bound."""
    if active:
        return min(count + 1, delay)
    return max(count - 1, 0)


def evaluate_signal_step(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    previous_histogram: float,
    reenter_count: int,
    sculp_count: int,
    reenter_delay: int,
    sculp_delay: int,
) -> SignalStep:
    """Reproduce the ordered crossover, sculp, re-entry, and close signals."""
    histogram = macd - signal
    cross_up = previous_macd <= previous_signal and macd > signal
    cross_down = previous_macd >= previous_signal and macd < signal
    if histogram >= 0.0:
        slowdown = previous_histogram > histogram
        reenter = previous_histogram < histogram
        sculp = previous_histogram > histogram
    else:
        slowdown = previous_histogram <= histogram
        reenter = previous_histogram > histogram
        sculp = previous_histogram < histogram

    next_reenter_count = _next_counter(reenter, reenter_count, reenter_delay)
    next_sculp_count = _next_counter(sculp, sculp_count, sculp_delay)
    entries: list[str] = []
    if cross_up:
        entries.append("LONG")
    if cross_down:
        entries.append("SHORT")
    if sculp and next_sculp_count >= sculp_delay:
        entries.append("SHORT" if histogram >= 0.0 else "LONG")
        next_sculp_count = 0
    if reenter and next_reenter_count >= reenter_delay:
        entries.append("LONG" if histogram >= 0.0 else "SHORT")
        next_reenter_count = 0

    return SignalStep(
        slowdown=slowdown,
        reenter=reenter,
        sculp=sculp,
        reenter_count=next_reenter_count,
        sculp_count=next_sculp_count,
        entry_sides=tuple(entries),
    )


class _MovingAverage:
    """Reproduce a selectable PineScript SMA or EMA."""

    def __init__(self, period: int, *, simple: bool) -> None:
        self.period = period
        self.simple = simple
        self.values: deque[float] = deque(maxlen=period)
        self.ema = ExponentialMovingAverage(period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period if self.simple else self.ema.initialized

    @property
    def value(self) -> float:
        if self.simple:
            return sum(self.values) / len(self.values)
        return self.ema.value

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        if not self.simple:
            self.ema.update_raw(value)

    def reset(self) -> None:
        self.values.clear()
        self.ema.reset()


class _Macd:
    """Calculate the FMZ MACD with independent average selections."""

    def __init__(
        self,
        fast_length: int,
        slow_length: int,
        signal_length: int,
        *,
        simple_oscillator: bool,
        simple_signal: bool,
    ) -> None:
        self.fast = _MovingAverage(fast_length, simple=simple_oscillator)
        self.slow = _MovingAverage(slow_length, simple=simple_oscillator)
        self.signal = _MovingAverage(signal_length, simple=simple_signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdClosingTurtleHybridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD closing hybrid strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    reenter_delay: PositiveInt = 2
    sculp_delay: PositiveInt = 4
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    simple_oscillator: bool = False
    simple_signal: bool = True
    ema_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MacdClosingTurtleHybrid(Strategy):
    """Bar-based migration of FMZ strategy 430558.

    Managed runtime contract (Strategy Refactor V3): the legacy 100% account-equity sizing
    (``position_size_pct``) is replaced by the shared capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` 1.0 of ``initial_capital`` at leverage 1).
    A reversal closes the opposite position reduce-only first and opens only once flat
    with nothing pending. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing pending;
    no entry on that path.
    """

    def __init__(self, config: MacdClosingTurtleHybridConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.trend_ema = ExponentialMovingAverage(config.ema_period)
        self.macd = _Macd(
            config.fast_length,
            config.slow_length,
            config.signal_smoothing,
            simple_oscillator=config.simple_oscillator,
            simple_signal=config.simple_signal,
        )
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.previous_histogram: float | None = None
        self.reenter_count = 0
        self.sculp_count = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        if self._risk_exit(bar):
            # Keep indicators current while the exit latch is active; no entry on this path.
            self._process_bar(bar, trade=False)
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.trend_ema.update_raw(close)
        self.macd.update_raw(close)
        if not self.macd.initialized:
            return

        macd = self.macd.line
        signal = self.macd.signal.value
        histogram = macd - signal
        previous = (self.previous_macd, self.previous_signal, self.previous_histogram)
        self.previous_macd = macd
        self.previous_signal = signal
        self.previous_histogram = histogram
        if any(value is None for value in previous):
            return

        step = evaluate_signal_step(
            previous_macd=previous[0],  # type: ignore[arg-type]
            previous_signal=previous[1],  # type: ignore[arg-type]
            macd=macd,
            signal=signal,
            previous_histogram=previous[2],  # type: ignore[arg-type]
            reenter_count=self.reenter_count,
            sculp_count=self.sculp_count,
            reenter_delay=self.config.reenter_delay,
            sculp_delay=self.config.sculp_delay,
        )
        self.reenter_count = step.reenter_count
        self.sculp_count = step.sculp_count
        if not trade or self._has_pending_orders():
            return

        # PineScript evaluates entry calls in source order; the final side is authoritative.
        reversing = False
        if step.entry_sides:
            reversing = self._enter_target_side(step.entry_sides[-1], close)
        # A reversal already closes the old side; the source's slowdown close then had no
        # effect on the new target, so it is skipped rather than sent twice.
        if step.slowdown and not reversing and self._position() != "FLAT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_target_side(self, target_side: str, close: float) -> bool:
        """Open the target side; returns True when a close-first reversal was requested."""
        current_side = self._position()
        if current_side == target_side:
            return False
        side = OrderSide.BUY if target_side == "LONG" else OrderSide.SELL
        if current_side != "FLAT":
            self._reverse(side, close)
            return True
        self._enter(side, close)
        return False

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.trend_ema.reset()
        self.macd.reset()
        self.previous_macd = None
        self.previous_signal = None
        self.previous_histogram = None
        self.reenter_count = 0
        self.sculp_count = 0
        self._exit_pending = False
        self._deferred_entry = None
