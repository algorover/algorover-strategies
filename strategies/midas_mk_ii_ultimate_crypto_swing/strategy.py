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


STRATEGY_SLUG = "midas-mk-ii-ultimate-crypto-swing"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def fmz_signal(
    previous_ema: float,
    previous_sma: float,
    ema: float,
    sma: float,
    histogram: float,
    previous_histogram: float,
    older_histogram: float,
) -> str | None:
    """Return the PineScript entry direction for one completed bar."""
    if crossover(previous_ema, previous_sma, ema, sma):
        if histogram >= 0.0 or histogram > previous_histogram > older_histogram:
            return "LONG"
    if crossunder(previous_ema, previous_sma, ema, sma):
        if histogram <= 0.0 or histogram < previous_histogram < older_histogram:
            return "SHORT"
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


class _MacdHistogram:
    """Calculate the PineScript MACD line, signal line, and histogram."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        macd_line = self.fast.value - self.slow.value
        self.signal.update_raw(macd_line)
        if self.signal.initialized:
            self.value = macd_line - self.signal.value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.value = 0.0


class MidasMkIiUltimateCryptoSwingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Midas Mk. II swing strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 21
    sma_length: PositiveInt = 55
    macd_fast_length: PositiveInt = 55
    macd_slow_length: PositiveInt = 89
    macd_signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.016


class MidasMkIiUltimateCryptoSwing(Strategy):
    """Bar-based migration of FMZ strategy 362089.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open side reduce-only first
    and opens the new side in ``on_position_closed`` only when flat with no pending order
    (the source submitted one two-unit netting order). The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending. A net position without a strategy
    position record (e.g. after a restart) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces the fixed 1-unit
    quantity), close-then-open reversals, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MidasMkIiUltimateCryptoSwingConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.sma = _RollingSma(config.sma_length)
        self.macd = _MacdHistogram(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.previous_ema: float | None = None
        self.previous_sma: float | None = None
        self.histograms: deque[float] = deque(maxlen=3)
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
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position = self._position()
        in_position = position != "FLAT"
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=position == "LONG",
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._process_bar(bar, trade=False)
                return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.ema.update_raw(close)
        self.sma.update_raw(close)
        self.macd.update_raw(close)
        if not self.ema.initialized or not self.sma.initialized or not self.macd.initialized:
            return

        ema = self.ema.value
        sma = self.sma.value
        previous_ema = self.previous_ema
        previous_sma = self.previous_sma
        self.previous_ema = ema
        self.previous_sma = sma
        self.histograms.append(self.macd.value)
        if not trade or previous_ema is None or previous_sma is None or len(self.histograms) < 3:
            return
        if self._has_pending_orders():
            return

        direction = fmz_signal(
            previous_ema,
            previous_sma,
            ema,
            sma,
            self.histograms[-1],
            self.histograms[-2],
            self.histograms[-3],
        )
        position = self._position()
        if direction is not None and direction != position:
            self._reverse_or_enter(direction, bar.close.as_double(), position)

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

    def _reverse_or_enter(self, direction: str, price: float, position: str) -> None:
        if position != "FLAT":
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (direction, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(direction, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._position() != "FLAT" or self._has_pending_orders():
            return
        self._enter(direction, price)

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

    def _enter(self, direction: str, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.sma.reset()
        self.macd.reset()
        self.previous_ema = None
        self.previous_sma = None
        self.histograms.clear()
        self._exit_pending = False
        self._deferred_entry = None
