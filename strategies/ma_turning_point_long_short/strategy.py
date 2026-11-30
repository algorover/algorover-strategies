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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ma-turning-point-long-short"


class TurningSignal(Enum):
    """Represent an entry emitted by a moving-average state transition."""

    LONG = "long"
    SHORT = "short"


def rate_of_change(current: float, previous: float) -> float | None:
    """Return Pine's percentage rate of change, or None for a zero base."""
    if previous == 0.0:
        return None
    return 100.0 * (current - previous) / previous


def selected_price(
    open_price: float,
    high: float,
    low: float,
    close: float,
    source: str,
) -> float:
    """Return the Pine price-source value for one completed bar."""
    if source == "open":
        return open_price
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "close":
        return close
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + 2.0 * close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    raise ValueError("price_source is not supported")


def update_turning_state(
    previous_roc: float | None,
    current_roc: float,
    threshold: float,
    was_up: bool,
    was_down: bool,
) -> tuple[bool, bool, TurningSignal | None]:
    """Apply Pine crossover state changes and return the resulting entry."""
    is_up = was_up
    is_down = was_down
    crossed_up = previous_roc is not None and previous_roc <= threshold < current_roc
    crossed_down = previous_roc is not None and previous_roc >= -threshold > current_roc

    if crossed_up:
        is_up = True
        is_down = False
    elif crossed_down:
        is_up = False
        is_down = True

    if is_up and was_down:
        return is_up, is_down, TurningSignal.LONG
    if is_down and was_up:
        return is_up, is_down, TurningSignal.SHORT
    return is_up, is_down, None


class MATurningPointLongShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the moving-average turning-point strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    price_source: str = "close"
    ma_period: PositiveInt = 25
    ma_type: str = "SMA"
    lookback: PositiveInt = 1
    min_slope_magnitude: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    # Legacy fixed quantity 1 HYPE x median daily close 61.146 USDT
    # (2026-05-22..2026-08-20) / (100000 x 10).
    order_fraction: PositiveFloat = 0.000061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734


class MATurningPointLongShort(Strategy):
    """Trade daily moving-average slope transitions from FMZ strategy 439051.

    V3 topology: one netting position with opposite-signal reversal. The single opening
    order is sized by the shared managed capital-fraction decision
    (``initial_capital x leverage x order_fraction``; the legacy fixed 1-unit quantity
    maps to ``order_fraction`` via the benchmark-window median close) against the
    Runtime snapshot of current equity, gross position and reserved opening orders. A
    reversal closes the actual position reduce-only first and opens the new side only
    in ``on_position_closed`` once flat with nothing pending. Migration-added loss exit:
    ``stop_loss_pct`` from the actual average fill, checked on completed bars; it
    cancels open orders and latches reduce-only closes until actually flat with no
    pending orders. The stop needs no stored state, so a position found after a
    restart is protected from its ``avg_px_open``; a net position without a strategy
    position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MATurningPointLongShortConfig) -> None:
        if config.ma_type not in {"SMA", "EMA"}:
            raise ValueError("ma_type must be SMA or EMA")
        if config.price_source not in {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}:
            raise ValueError("price_source is not supported")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ma_period) if config.ma_type == "EMA" else None
        self.close_window: deque[float] = deque(maxlen=config.ma_period)
        self.ma_history: deque[float] = deque(maxlen=config.lookback + 1)
        self.previous_roc: float | None = None
        self.ma_up = False
        self.ma_down = False
        self._exit_pending = False
        self._deferred_entry: tuple[TurningSignal, float] | None = None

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
            self._process_price(self._selected_bar_price(data), allow_entry=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._process_price(self._selected_bar_price(bar), allow_entry=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(
            instrument_id,
        )
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                return
        if signal is not None:
            self._enter_or_reverse(signal, bar.close.as_double())

    def _selected_bar_price(self, bar: Bar) -> float:
        return selected_price(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            self.config.price_source,
        )

    def _process_price(self, price: float, allow_entry: bool) -> TurningSignal | None:
        """Update the selected average and persistent Pine trend state."""
        average = self._update_average(price)
        if average is None:
            return None

        self.ma_history.append(average)
        if len(self.ma_history) <= self.config.lookback:
            return None
        roc = rate_of_change(self.ma_history[-1], self.ma_history[0])
        if roc is None:
            return None

        threshold = self.config.min_slope_magnitude * 0.01
        self.ma_up, self.ma_down, signal = update_turning_state(
            self.previous_roc,
            roc,
            threshold,
            self.ma_up,
            self.ma_down,
        )
        self.previous_roc = roc
        return signal if allow_entry else None

    def _update_average(self, close: float) -> float | None:
        """Return the selected average after consuming one completed bar."""
        self.close_window.append(close)
        if self.ema is not None:
            self.ema.update_raw(close)
            return self.ema.value if self.ema.initialized else None
        if len(self.close_window) < self.config.ma_period:
            return None
        return sum(self.close_window) / self.config.ma_period

    def _enter_or_reverse(self, signal: TurningSignal, price: float) -> None:
        """Preserve Pine's no-pyramiding entry and reversal lifecycle."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (signal is TurningSignal.LONG and is_long) or (
            signal is TurningSignal.SHORT and is_short
        ):
            return
        if self._has_pending_orders():
            return
        if is_long or is_short:
            # Close the actual position reduce-only first; open only once flat.
            self._deferred_entry = (signal, price)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(signal, price)

    def on_position_closed(self, event) -> None:
        flat = not self._open_positions()
        if self._exit_pending and flat and not self._has_pending_orders():
            self._exit_pending = False
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        signal, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not flat or self._has_pending_orders():
            return
        self._submit_entry(signal, price)

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, signal: TurningSignal, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if signal is TurningSignal.LONG else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        if self.ema is not None:
            self.ema.reset()
        self.close_window.clear()
        self.ma_history.clear()
        self.previous_roc = None
        self.ma_up = False
        self.ma_down = False
        self._exit_pending = False
        self._deferred_entry = None
