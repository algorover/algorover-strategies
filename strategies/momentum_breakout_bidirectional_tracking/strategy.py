from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class SimpleMovingAverage:
    """Calculate a simple average after a complete window is available."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        """Add one value and return the current average when initialized."""
        self.values.append(value)
        if len(self.values) < self.values.maxlen:  # type: ignore[arg-type]
            return None
        return sum(self.values) / len(self.values)


class SourceDmi:
    """Reproduce the source's SMA-based directional movement calculation."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.true_range = SimpleMovingAverage(period)
        self.plus_movement = SimpleMovingAverage(period)
        self.minus_movement = SimpleMovingAverage(period)
        self.dx = SimpleMovingAverage(period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None

    def update(self, high: float, low: float) -> tuple[float, float, float] | None:
        """Return ``(plus_di, minus_di, adx)`` after both SMA stages initialize."""
        if self.previous_high is None or self.previous_low is None:
            self.previous_high = high
            self.previous_low = low
            return None

        high_change = high - self.previous_high
        low_change = self.previous_low - low
        source_range = max(high_change, low_change)
        plus_dm = max(high_change, 0.0) if high_change > low_change else 0.0
        minus_dm = max(low_change, 0.0) if low_change > high_change else 0.0
        self.previous_high = high
        self.previous_low = low

        average_range = self.true_range.update(source_range)
        average_plus = self.plus_movement.update(plus_dm)
        average_minus = self.minus_movement.update(minus_dm)
        if average_range is None or average_plus is None or average_minus is None:
            return None
        if average_range == 0.0:
            return None

        plus_di = 100.0 * average_plus / average_range
        minus_di = 100.0 * average_minus / average_range
        directional_sum = plus_di + minus_di
        if directional_sum == 0.0:
            return None
        dx = 100.0 * abs(plus_di - minus_di) / directional_sum
        adx = self.dx.update(dx)
        if adx is None:
            return None
        return plus_di, minus_di, adx


class SignalEngine:
    """Evaluate source HiLo crossovers and directional-strength thresholds."""

    def __init__(
        self,
        hilo_period: int,
        adx_period: int,
        adx_threshold: float,
        di_threshold: float,
    ) -> None:
        self.highs: deque[float] = deque(maxlen=hilo_period)
        self.lows: deque[float] = deque(maxlen=hilo_period)
        self.dmi = SourceDmi(adx_period)
        self.adx_threshold = adx_threshold
        self.di_threshold = di_threshold
        self.previous_close: float | None = None
        self.previous_midpoint: float | None = None

    def update(self, high: float, low: float, close: float) -> str | None:
        """Return ``LONG``, ``SHORT``, or no action for one completed source bar."""
        self.highs.append(high)
        self.lows.append(low)
        midpoint = None
        if len(self.highs) == self.highs.maxlen:
            midpoint = (max(self.highs) + min(self.lows)) / 2.0

        crossed_up = (
            midpoint is not None
            and self.previous_midpoint is not None
            and self.previous_close is not None
            and close > midpoint
            and self.previous_close <= self.previous_midpoint
        )
        crossed_down = (
            midpoint is not None
            and self.previous_midpoint is not None
            and self.previous_close is not None
            and close < midpoint
            and self.previous_close >= self.previous_midpoint
        )
        self.previous_close = close
        self.previous_midpoint = midpoint

        values = self.dmi.update(high, low)
        if values is None:
            return None
        plus_di, minus_di, adx = values
        if crossed_up and adx > self.adx_threshold and plus_di > self.di_threshold:
            return "LONG"
        if crossed_down and adx > self.adx_threshold and minus_di > self.di_threshold:
            return "SHORT"
        return None


STRATEGY_SLUG = "momentum-breakout-bidirectional-tracking"


class MomentumBreakoutBidirectionalTrackingStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving the representable defaults of FMZ strategy 435709."""

    instrument_id: InstrumentId
    bar_type: BarType
    hilo_period: PositiveInt = 14
    offset: float = 0.0
    trigger: PositiveInt = 1
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    di_threshold: PositiveFloat = 50.0
    backtest_candles: PositiveInt = 1000
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 28
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.2233


class MomentumBreakoutBidirectionalTrackingStrategy(Strategy):
    """Daily-bar migration of the FMZ bidirectional momentum breakout strategy.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed 1-unit order is
    replaced by the shared capital-fraction decision with the Runtime exposure snapshot
    (``order_fraction`` maps 1 ETH at the benchmark-window median close). A reversal
    closes the opposite position reduce-only first and opens only once flat with nothing
    pending. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed daily bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing
    pending; no entry on that path. A position without a strategy position record (for
    example after a restart) is closed.
    """

    def __init__(self, config: MomentumBreakoutBidirectionalTrackingStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source daily timeframe")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Build an empty signal engine from the immutable strategy config."""
        return SignalEngine(
            hilo_period=self.config.hilo_period,
            adx_period=self.config.adx_period,
            adx_threshold=self.config.adx_threshold,
            di_threshold=self.config.di_threshold,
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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        direction = self._update_signal(bar)
        if self._risk_exit(bar):
            return
        if direction is None or self._has_pending():
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._reverse_to(side, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Update all source indicators and return the completed-bar action."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry = None
