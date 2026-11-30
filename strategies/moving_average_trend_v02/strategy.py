from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "moving-average-trend-v02"


class _SimpleMovingAverage:
    """Maintain a fixed-size simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _CrossDuration:
    """Count consecutive bars on the current side of two moving averages."""

    def __init__(self) -> None:
        self.value = 0

    def update(self, fast: float, slow: float) -> int:
        if fast < slow:
            self.value = self.value - 1 if self.value <= 0 else -1
        elif fast > slow:
            self.value = self.value + 1 if self.value >= 0 else 1
        else:
            self.value = 0
        return self.value

    def reset(self) -> None:
        self.value = 0


def fmz_signal(
    position: str,
    cross_duration: int,
    entry_trough: int,
    exit_peak: int,
    enter_period: int,
    exit_period: int,
    close: float,
    entry_price: float | None,
    profit_distance: float,
) -> tuple[str | None, int, int]:
    """Return the FMZ action and its persistent entry and exit extrema."""
    if position == "FLAT" and cross_duration < 0:
        if entry_trough >= cross_duration:
            return None, cross_duration, exit_peak
        if cross_duration >= entry_trough + enter_period:
            return "ENTER_LONG", entry_trough, exit_peak
    elif position == "LONG" and cross_duration > 0:
        if exit_peak <= cross_duration:
            return None, entry_trough, cross_duration
        if (
            cross_duration <= exit_peak - exit_period
            and entry_price is not None
            and close > entry_price + profit_distance
        ):
            return "EXIT_LONG", entry_trough, exit_peak
    return None, entry_trough, exit_peak


class MovingAverageTrendV02Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ moving-average trend strategy 21369."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 2
    slow_period: PositiveInt = 4
    enter_period: PositiveInt = 1
    exit_fast_period: PositiveInt = 2
    exit_slow_period: PositiveInt = 4
    exit_period: PositiveInt = 2
    ma_type: int = 0
    profit_distance: PositiveFloat = 4.0
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class MovingAverageTrendV02(Strategy):
    """Long-only bar-based migration of FMZ strategy 21369.

    Strategy Refactor V3: the entry goes only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    free-balance ``position_ratio``). The source exits only above the profit distance;
    the added ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (so it also covers a restart, where the in-memory entry
    price is lost); a net position without a strategy position record is closed. Risk
    exits latch until flat with nothing pending.
    """

    def __init__(self, config: MovingAverageTrendV02Config) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("Entry fast period must be less than slow period")
        if config.exit_fast_period >= config.exit_slow_period:
            raise ValueError("Exit fast period must be less than slow period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.ma_type not in (0, 1):
            raise ValueError("Moving average type must be zero or one")

        average_type = ExponentialMovingAverage if config.ma_type == 0 else _SimpleMovingAverage
        self.entry_fast = average_type(config.fast_period)
        self.entry_slow = average_type(config.slow_period)
        self.exit_fast = average_type(config.exit_fast_period)
        self.exit_slow = average_type(config.exit_slow_period)
        self.entry_cross = _CrossDuration()
        self.exit_cross = _CrossDuration()
        self.entry_trough = 0
        self.exit_peak = 0
        self.entry_price: float | None = None
        self.instrument: Instrument | None = None
        self._exit_pending = False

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
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=not self._risk_gate(bar))

    def _risk_gate(self, bar: Bar) -> bool:
        """Run the loss exit; True while a latched exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            return self._latch_exit(in_position)
        return False

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.entry_fast.update_raw(close)
        self.entry_slow.update_raw(close)
        self.exit_fast.update_raw(close)
        self.exit_slow.update_raw(close)
        if not all(
            average.initialized
            for average in (self.entry_fast, self.entry_slow, self.exit_fast, self.exit_slow)
        ):
            return

        entry_duration = self.entry_cross.update(self.entry_fast.value, self.entry_slow.value)
        exit_duration = self.exit_cross.update(self.exit_fast.value, self.exit_slow.value)
        if not trade or self._has_pending_orders():
            return

        position = "LONG" if self.portfolio.is_net_long(self.config.instrument_id) else "FLAT"
        duration = entry_duration if position == "FLAT" else exit_duration
        action, self.entry_trough, self.exit_peak = fmz_signal(
            position,
            duration,
            self.entry_trough,
            self.exit_peak,
            self.config.enter_period,
            self.config.exit_period,
            close,
            self.entry_price,
            self.config.profit_distance,
        )
        if action == "ENTER_LONG":
            if self._enter_long(close):
                self.entry_trough = 0
        elif action == "EXIT_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.exit_peak = 0

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, close: float) -> bool:
        quantity = self._qty(close)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.entry_price = close
        self.submit_order(order)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for average in (self.entry_fast, self.entry_slow, self.exit_fast, self.exit_slow):
            average.reset()
        self.entry_cross.reset()
        self.exit_cross.reset()
        self.entry_trough = 0
        self.exit_peak = 0
        self.entry_price = None
        self._exit_pending = False
