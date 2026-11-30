from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sideways-breakthrough-oscillation-strategy"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


def crossed(first: float, second: float, previous_first: float, previous_second: float) -> bool:
    """Return whether two series crossed in either direction on the current bar."""
    return (first > second and previous_first <= previous_second) or (
        first < second and previous_first >= previous_second
    )


class KeltnerState:
    """Maintain the source channel using the source's two simple moving averages."""

    def __init__(self, length: int, multiplier: float, use_true_range: bool) -> None:
        self.length = length
        self.multiplier = multiplier
        self.use_true_range = use_true_range
        self._sources: deque[float] = deque(maxlen=length)
        self._ranges: deque[float] = deque(maxlen=length)
        self._previous_close: float | None = None
        self.source = 0.0
        self.upper = 0.0
        self.lower = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._sources) == self.length and len(self._ranges) == self.length

    def update(self, *, open_price: float, high: float, low: float, close: float) -> None:
        """Update the channel once with a completed bar."""
        bar_range = high - low
        if self.use_true_range and self._previous_close is not None:
            bar_range = max(
                bar_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._sources.append(open_price)
        self._ranges.append(bar_range)
        self._previous_close = close
        self.source = open_price
        if self.initialized:
            middle = sum(self._sources) / self.length
            average_range = sum(self._ranges) / self.length
            width = average_range * self.multiplier
            self.upper = middle + width
            self.lower = middle - width

    def reset(self) -> None:
        self._sources.clear()
        self._ranges.clear()
        self._previous_close = None
        self.source = self.upper = self.lower = 0.0


def channel_crosses(
    *,
    source: float,
    lower: float,
    upper: float,
    previous_source: float,
    previous_lower: float,
    previous_upper: float,
) -> tuple[bool, bool]:
    """Return lower-band and upper-band crosses in source execution order."""
    lower_cross = crossed(lower, source, previous_lower, previous_source)
    upper_cross = crossed(source, upper, previous_source, previous_upper)
    return lower_cross, upper_cross


class SidewaysBreakthroughOscillationStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the open-price Keltner channel reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    use_true_range: bool = True
    length: PositiveInt = 20
    multiplier: float = 4.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class SidewaysBreakthroughOscillationStrategy(Strategy):
    """Trade both sides when the bar open crosses either Keltner channel band.

    A lower-band cross targets a long position and an upper-band cross targets
    a short position. The opposite signal closes and reverses the open position,
    matching the source entry and close calls. The source has no stop loss or
    take-profit behavior.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size`` (1 BTC mapped to ``order_fraction`` at the benchmark-window
    median close); reversals close reduce-only first and open only once flat; an
    added ``stop_loss_pct`` from the average fill latches reduce-only closes.
    """

    def __init__(self, config: SidewaysBreakthroughOscillationStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.channel = KeltnerState(
            length=config.length,
            multiplier=config.multiplier,
            use_true_range=config.use_true_range,
        )
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        was_initialized = self.channel.initialized
        previous_source = self.channel.source
        previous_lower = self.channel.lower
        previous_upper = self.channel.upper
        self._update(bar)
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if not was_initialized or not self.channel.initialized or self._has_pending():
            return
        lower_cross, upper_cross = channel_crosses(
            source=self.channel.source,
            lower=self.channel.lower,
            upper=self.channel.upper,
            previous_source=previous_source,
            previous_lower=previous_lower,
            previous_upper=previous_upper,
        )
        # The source submits the short entry after the long entry when both fire.
        if upper_cross and side != -1:
            self._reverse_to(-1, side, close)
        elif lower_cross and not upper_cross and side != 1:
            self._reverse_to(1, side, close)

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _update(self, bar: Bar) -> None:
        self.channel.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _stop_hit(self, bar: Bar, side: int) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_breached(
            side=side, average_entry=average_entry, high=bar.high.as_double(),
            low=bar.low.as_double(), stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.channel.reset()
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
