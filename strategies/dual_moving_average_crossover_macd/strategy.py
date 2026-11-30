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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-macd"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def fmz_signal(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    close: float,
    trend_average: float,
) -> str | None:
    """Return the FMZ entry direction for one completed bar."""
    if crossover(previous_macd, previous_signal, macd, signal):
        if macd < 0.0 and signal < 0.0 and close > trend_average:
            return "LONG"
    if crossunder(previous_macd, previous_signal, macd, signal):
        if macd > 0.0 and signal > 0.0 and close < trend_average:
            return "SHORT"
    return None


def exit_signal(
    position: str,
    entry_price: float,
    high: float,
    low: float,
    long_take_profit_pct: float,
    short_take_profit_pct: float,
    stop_loss_pct: float,
) -> str | None:
    """Return the first bar-based protective exit reached by the FMZ levels."""
    if position == "LONG":
        if low <= entry_price * (1.0 - stop_loss_pct / 100.0):
            return "STOP"
        if high >= entry_price * (1.0 + long_take_profit_pct / 100.0):
            return "TAKE_PROFIT"
    elif position == "SHORT":
        if high >= entry_price * (1.0 + stop_loss_pct / 100.0):
            return "STOP"
        if low <= entry_price * (1.0 - short_take_profit_pct / 100.0):
            return "TAKE_PROFIT"
    return None


class _RollingSma:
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


class _Macd:
    """Calculate the configurable FMZ oscillator and signal line."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        sma_source: bool,
        sma_signal: bool,
    ) -> None:
        average_type = _RollingSma if sma_source else ExponentialMovingAverage
        self.fast = average_type(fast_period)
        self.slow = average_type(slow_period)
        self.signal = _RollingSma(signal_period) if sma_signal else ExponentialMovingAverage(signal_period)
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


class DualMovingAverageCrossoverMacdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-crossover MACD strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    sma_source: bool = False
    sma_signal: bool = False
    trend_length: PositiveInt = 200
    short_take_profit_pct: PositiveFloat = 2.0
    long_take_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.015


class DualMovingAverageCrossoverMacd(Strategy):
    """Bar-based migration of FMZ strategy 442516.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). The source's single
    double-size reversal order is replaced by a reduce-only close followed by
    a deferred entry that opens only after ``on_position_closed`` proves the
    account flat with no pending orders. Stop-loss/take-profit exits (anchored
    to the entry signal close, as in the source) latch: cancel open orders and
    keep closing reduce-only until flat with nothing pending. A position
    without an armed entry price is closed rather than held unprotected.
    """

    def __init__(self, config: DualMovingAverageCrossoverMacdConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.macd = _Macd(
            config.fast_length,
            config.slow_length,
            config.signal_length,
            config.sma_source,
            config.sma_signal,
        )
        self.trend_average = _RollingSma(config.trend_length)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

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
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.macd.update_raw(close)
        self.trend_average.update_raw(close)
        if not self.macd.initialized or not self.trend_average.initialized:
            return

        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or previous_macd is None or previous_signal is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        position = self._position()
        if position != "FLAT" and not self._exit_pending:
            protective_exit = "UNARMED" if self.entry_price is None else exit_signal(
                position,
                self.entry_price,
                high,
                low,
                self.config.long_take_profit_pct,
                self.config.short_take_profit_pct,
                self.config.stop_loss_pct,
            )
            if protective_exit is not None:
                self._exit_pending = True
                self.entry_price = None
        if self._exit_pending:
            if self._latch_exit():
                return
            position = "FLAT"
        if self._has_pending_orders():
            return

        direction = fmz_signal(
            previous_macd,
            previous_signal,
            macd,
            signal,
            close,
            self.trend_average.value,
        )
        if direction is None or direction == position:
            return
        if position != "FLAT":
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (direction, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(direction, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._open(direction, price)

    def _open(self, direction: str, price: float) -> None:
        """Enter and anchor protective levels to the signal close, as in the source."""
        if self._enter(direction, price):
            self.entry_price = price

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False


    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _enter(self, direction: str, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _quantity(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        self.trend_average.reset()
        self.previous_macd = None
        self.previous_signal = None
        self.entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
