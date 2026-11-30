from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "glory-hole-breakout"


class WilderRma:
    """Calculate Pine Script's RMA after a simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the current value when initialized."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineAdx:
    """Maintain the ADX value produced by the source Pine v2 functions."""

    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self.true_range = WilderRma(di_length)
        self.plus_movement = WilderRma(di_length)
        self.minus_movement = WilderRma(di_length)
        self.adx = WilderRma(adx_smoothing)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return ADX after both Wilder smoothing windows are initialized."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            up = high - self.previous_high  # type: ignore[operator]
            down = self.previous_low - low  # type: ignore[operator]
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        denominator = smoothed_range if smoothed_range != 0.0 else 1.0
        plus_di = 100.0 * smoothed_plus / denominator
        minus_di = 100.0 * smoothed_minus / denominator
        directional_sum = plus_di + minus_di
        dx_denominator = directional_sum if directional_sum != 0.0 else 1.0
        return self.adx.update(100.0 * abs(plus_di - minus_di) / dx_denominator)


def select_source(
    source: str,
    open_price: float,
    high: float,
    low: float,
    close: float,
) -> float:
    """Return the Pine price source selected by the configuration."""
    if source == "close":
        return close
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "open":
        return open_price
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + close + close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    raise ValueError(f"Unsupported source: {source}")


class SignalEngine:
    """Evaluate the source SMA position and strict ADX conjunctions."""

    def __init__(
        self,
        sma_length: int,
        source: str,
        adx_threshold: float,
        adx_smoothing: int,
        di_length: int,
    ) -> None:
        self.sma_length = sma_length
        self.source = source
        self.adx_threshold = adx_threshold
        self.sources: deque[float] = deque(maxlen=sma_length)
        self.adx = PineAdx(di_length=di_length, adx_smoothing=adx_smoothing)

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> str | None:
        """Return ``LONG`` or ``SHORT`` for a completed bar, otherwise no signal."""
        source_value = select_source(self.source, open_price, high, low, close)
        self.sources.append(source_value)
        adx = self.adx.update(high, low, close)
        if len(self.sources) < self.sma_length or adx is None:
            return None

        sma = sum(self.sources) / self.sma_length
        if sma < close and sma < open_price and sma > low and adx > self.adx_threshold:
            return "LONG"
        if sma > close and sma > open_price and sma < high and adx > self.adx_threshold:
            return "SHORT"
        return None


class GloryHoleBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 430124 daily-bar strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 20
    source: str = "close"
    adx_threshold: PositiveFloat = 30.0
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6434
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class GloryHoleBreakout(Strategy):
    """Faithful bar-based migration of FMZ strategy 430124.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no pending orders; it never opens
    while the opposite position is live. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual average
    entry price (read from the cache every bar, so it also covers a restart), then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces the fixed
    1.0 contract trade_size), close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GloryHoleBreakoutConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source one-day timeframe")
        select_source(config.source, 1.0, 1.0, 1.0, 1.0)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Create a clean signal engine from the immutable strategy config."""
        return SignalEngine(
            sma_length=self.config.sma_length,
            source=self.config.source,
            adx_threshold=self.config.adx_threshold,
            adx_smoothing=self.config.adx_smoothing,
            di_length=self.config.di_length,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        direction = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = is_short = False
        if direction is None or self._has_pending():
            return
        if (direction == "LONG" and is_long) or (direction == "SHORT" and is_short):
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if is_long or is_short:
            # Close the opposite side first; open only once on_position_closed proves flat.
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _update_signal(self, bar: Bar) -> str | None:
        """Update indicators from one completed source bar and return its direction."""
        return self.signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit a managed-size market entry."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Completed-bar loss exit from the actual average entry price (restart safe)."""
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

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._exit_pending = False
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signals = self._new_signal_engine()
