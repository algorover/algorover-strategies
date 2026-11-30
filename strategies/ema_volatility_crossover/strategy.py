from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-volatility-crossover"

EntrySide = Literal["long", "short"]
PositionSide = Literal["flat", "long", "short"]


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def entry_signal(
    *,
    previous_fast_ema: float,
    previous_slow_ema: float,
    fast_ema: float,
    slow_ema: float,
    previous_volatility: float,
    volatility: float,
) -> EntrySide | None:
    """Return the source entry side from EMA and volatility changes."""
    if crossover(previous_fast_ema, previous_slow_ema, fast_ema, slow_ema):
        return "long" if volatility > previous_volatility else None
    if crossover(previous_slow_ema, previous_fast_ema, slow_ema, fast_ema):
        return "short" if volatility < previous_volatility else None
    return None


class _RollingPopulationStdDev:
    """Track Pine's default population standard deviation over closing prices."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        if not self.initialized:
            raise RuntimeError("Standard deviation is not initialized")
        mean = sum(self.values) / self.period
        return sqrt(sum((value - mean) ** 2 for value in self.values) / self.period)

    def update_raw(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class EmaVolatilityCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ EMA and volatility crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_plot_period: PositiveInt = 3
    ema_fast_period: PositiveInt = 9
    ema_slow_period: PositiveInt = 30
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    band_length: PositiveInt = 20
    band_multiplier: PositiveFloat = 2.0
    volatility_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372114
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.45


class EmaVolatilityCrossoverStrategy(Strategy):
    """Bar-based migration of FMZ strategy 442967.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; ``order_fraction`` replaces the legacy fixed 1-unit order.
    An opposite signal closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders,
    instead of one netting order sized as target plus the old position. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price (a net position
    without a strategy position record, e.g. after a restart, is closed), then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaVolatilityCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.ema_fast_period >= config.ema_slow_period:
            raise ValueError("Fast EMA period must be less than slow EMA period")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("MACD fast period must be less than MACD slow period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.ema_fast_period)
        self.slow_ema = ExponentialMovingAverage(config.ema_slow_period)
        self.volatility = _RollingPopulationStdDev(config.volatility_period)
        self.previous_fast_ema: float | None = None
        self.previous_slow_ema: float | None = None
        self.previous_volatility: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[EntrySide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._process_bar(bar, trade=True)
        position_side = self._position_side()
        in_position = position_side != "flat"
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=position_side == "long",
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            position_side, in_position = "flat", False
        if side is None or side == position_side or self._has_pending_orders():
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _process_bar(self, bar: Bar, *, trade: bool) -> EntrySide | None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.volatility.update_raw(close)
        if not self.fast_ema.initialized or not self.slow_ema.initialized or not self.volatility.initialized:
            return None

        fast_ema = self.fast_ema.value
        slow_ema = self.slow_ema.value
        volatility = self.volatility.value
        previous_fast_ema = self.previous_fast_ema
        previous_slow_ema = self.previous_slow_ema
        previous_volatility = self.previous_volatility
        self.previous_fast_ema = fast_ema
        self.previous_slow_ema = slow_ema
        self.previous_volatility = volatility
        if (
            not trade
            or previous_fast_ema is None
            or previous_slow_ema is None
            or previous_volatility is None
        ):
            return None

        return entry_signal(
            previous_fast_ema=previous_fast_ema,
            previous_slow_ema=previous_slow_ema,
            fast_ema=fast_ema,
            slow_ema=slow_ema,
            previous_volatility=previous_volatility,
            volatility=volatility,
        )

    def _enter(self, side: EntrySide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                quantity=quantity,
            ),
        )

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

    def _position_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "long"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "short"
        return "flat"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.volatility.reset()
        self.previous_fast_ema = None
        self.previous_slow_ema = None
        self.previous_volatility = None
        self._exit_pending = False
        self._deferred_entry = None
