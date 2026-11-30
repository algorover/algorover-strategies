from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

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


STRATEGY_SLUG = "z-score-with-signals"


PositionSide = Literal[-1, 0, 1]


class SourceZScore:
    """Calculate the source average of high and low population z-scores."""

    def __init__(self, lookback_period: int) -> None:
        if lookback_period <= 0:
            raise ValueError("lookback_period must be positive")
        self.lookback_period = lookback_period
        self._highs: deque[float] = deque(maxlen=lookback_period)
        self._lows: deque[float] = deque(maxlen=lookback_period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self._highs) == self.lookback_period

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self.value = None
        if not self.initialized:
            return
        high_mean = sum(self._highs) / self.lookback_period
        low_mean = sum(self._lows) / self.lookback_period
        high_deviation = sqrt(
            sum((item - high_mean) ** 2 for item in self._highs) / self.lookback_period,
        )
        low_deviation = sqrt(
            sum((item - low_mean) ** 2 for item in self._lows) / self.lookback_period,
        )
        if high_deviation == 0.0 or low_deviation == 0.0:
            return
        high_z_score = (high - high_mean) / high_deviation
        low_z_score = (low - low_mean) / low_deviation
        self.value = (high_z_score + low_z_score) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


def signal_direction(z_score: float | None, threshold: float) -> PositionSide:
    """Return the source entry direction with its strict threshold comparisons."""
    if z_score is None:
        return 0
    if z_score < -threshold:
        return 1
    if z_score > threshold:
        return -1
    return 0


class ZScoreWithSignalsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 361834."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 500
    threshold: PositiveFloat = 2.5
    warmup_days: PositiveInt = 21
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767095


class ZScoreWithSignalsStrategy(Strategy):
    """Trade hourly high-low z-score extremes in the source direction.

    V3: the source reversal order (close quantity plus fixed quantity) is split:
    the open side is closed reduce-only first and the new side opens only once
    actually flat with no pending orders (``on_position_closed``), sized from
    ``initial_capital x leverage x order_fraction`` under the Runtime
    current-equity exposure cap. An added ``stop_loss_pct`` from the actual
    average fill closes reduce-only through a persistent exit latch.
    """

    def __init__(self, config: ZScoreWithSignalsStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.z_score = SourceZScore(config.lookback_period)
        self._exit_pending = False
        self._deferred_entry: tuple[PositionSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        self.z_score.update(bar.high.as_double(), bar.low.as_double())
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        current_side = self._current_side()
        in_position = current_side != 0
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=current_side == 1,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            current_side = 0
        if self._has_pending():
            return
        direction = signal_direction(self.z_score.value, float(self.config.threshold))
        if direction != 0 and direction != current_side:
            self._submit_market_target(direction, current_side, bar.close.as_double())

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_target(self, target: PositionSide, current_side: PositionSide, price: float) -> None:
        """Open one source position, or close the opposite side first (no same-side pyramiding)."""
        if current_side != 0:
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(target, price)

    def _open(self, target: PositionSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._open(target, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.z_score.reset()
        self._exit_pending = False
        self._deferred_entry = None
