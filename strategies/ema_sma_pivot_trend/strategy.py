from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum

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


STRATEGY_SLUG = "ema-sma-pivot-trend"


class SignalDirection(Enum):
    """Represent a valid completed-bar crossover direction."""

    LONG = "long"
    SHORT = "short"


class PineEma:
    """Calculate an EMA with Pine's initial simple-average seed."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("The EMA period must be positive")
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
            self.seed.clear()
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class EmaSmaPivotSignalState:
    """Track Pine-compatible moving averages, pivots, and crossover validity."""

    def __init__(self, pivot_period: int, sma1_length: int, sma2_length: int) -> None:
        if min(pivot_period, sma1_length, sma2_length) < 1:
            raise ValueError("Indicator periods must be positive")
        self.pivot_period = pivot_period
        self.ema_fast = PineEma(8)
        self.ema_slow = PineEma(21)
        self.fast_values: deque[float] = deque(maxlen=sma1_length)
        self.slow_values: deque[float] = deque(maxlen=sma2_length)
        self.highs: deque[float] = deque(maxlen=2 * pivot_period + 1)
        self.lows: deque[float] = deque(maxlen=2 * pivot_period + 1)
        self.sma1_length = sma1_length
        self.sma2_length = sma2_length
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.last_pivot_bar: int | None = None
        self.bar_index = -1

    def update(self, high: float, low: float, close: float) -> SignalDirection | None:
        """Return a signal when a crossover occurs within three pivot-confirmation bars."""
        self.bar_index += 1
        self.highs.append(high)
        self.lows.append(low)
        if self._pivot_confirmed():
            self.last_pivot_bar = self.bar_index

        ema_fast = self.ema_fast.update(close)
        ema_slow = self.ema_slow.update(close)
        fast = self._update_sma(self.fast_values, ema_fast, self.sma1_length)
        slow = self._update_sma(self.slow_values, ema_slow, self.sma2_length)
        if fast is None or slow is None:
            return None

        direction: SignalDirection | None = None
        if self.previous_fast is not None and self.previous_slow is not None:
            if self.previous_fast <= self.previous_slow and fast > slow:
                direction = SignalDirection.LONG
            elif self.previous_fast >= self.previous_slow and fast < slow:
                direction = SignalDirection.SHORT
        self.previous_fast = fast
        self.previous_slow = slow

        if self.last_pivot_bar is None or self.bar_index - self.last_pivot_bar > 3:
            return None
        return direction

    def _pivot_confirmed(self) -> bool:
        window_size = 2 * self.pivot_period + 1
        if len(self.highs) < window_size:
            return False
        center = self.pivot_period
        highs = list(self.highs)
        lows = list(self.lows)
        pivot_high = all(highs[center] > value for index, value in enumerate(highs) if index != center)
        pivot_low = all(lows[center] < value for index, value in enumerate(lows) if index != center)
        return pivot_high or pivot_low

    @staticmethod
    def _update_sma(
        values: deque[float],
        value: float | None,
        period: int,
    ) -> float | None:
        if value is None:
            return None
        values.append(value)
        if len(values) < period:
            return None
        return sum(values) / period

    def reset(self) -> None:
        self.__init__(self.pivot_period, self.sma1_length, self.sma2_length)


class EmaSmaPivotTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily EMA/SMA crossover gated by confirmed pivots."""

    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 2
    sma1_length: PositiveInt = 8
    sma2_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.06392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.079


class EmaSmaPivotTrend(Strategy):
    """Preserve the completed daily-bar signal behavior of FMZ strategy 476244.

    Managed runtime contract: every entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1 BTC maps to ``order_fraction`` at 10x). A reversal cancels orders,
    closes reduce-only and opens only once flat with no working orders. Added
    risk exit: ``stop_loss_pct`` from the actual average fill on completed
    bars; a hit, or a position without a strategy position record (e.g. after
    a restart), cancels orders and latches reduce-only closes until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, fill-based percent stop and exit latch.
    """

    def __init__(self, config: EmaSmaPivotTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[SignalDirection, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_state = EmaSmaPivotSignalState(
            config.pivot_period,
            config.sma1_length,
            config.sma2_length,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        direction = self._update_signal(bar)
        # A reversal that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and not self._exit_pending and self._stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._run_exit_latch()
            return
        if direction is None:
            return

        if (direction is SignalDirection.LONG and is_long) or (
            direction is SignalDirection.SHORT and is_short
        ):
            return
        if self._open_orders():
            return
        close = bar.close.as_double()
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once actually flat.
            self._pending_entry = (direction, close)
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._submit_entry(direction, close)

    def _update_signal(self, bar: Bar) -> SignalDirection | None:
        return self.signal_state.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _submit_entry(self, direction: SignalDirection, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        direction, price = pending
        self._submit_entry(direction, price)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
        self._exit_pending = False
        self._pending_entry = None
