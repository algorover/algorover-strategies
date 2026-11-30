from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-macd-trend-reversal"
SOURCE_EMA_PERIOD = 10
SOURCE_SMA_PERIOD = 20


def entry_signal(
    ema_value: float,
    sma_value: float,
    macd_value: float,
    signal_value: float,
) -> bool:
    """Return whether the source long-entry conditions hold on the current bar."""
    return (
        ema_value > sma_value
        and macd_value > signal_value
        and macd_value < 0.0
        and signal_value < 0.0
    )


def source_close_signal(
    previous_delta: float,
    delta: float,
    macd_value: float,
    signal_value: float,
) -> bool:
    """Return whether the source computes its close condition on the current bar."""
    return (
        previous_delta >= 0.0
        and delta < 0.0
        and macd_value > 0.0
        and signal_value > 0.0
    )


class _RollingSma:
    """Maintain a fixed-window simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        self.value = sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0


class _SignalState:
    """Compute the moving averages and MACD values used by the source."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int) -> None:
        self.trend_ema = ExponentialMovingAverage(SOURCE_EMA_PERIOD)
        self.trend_sma = _RollingSma(SOURCE_SMA_PERIOD)
        self.fast_ema = ExponentialMovingAverage(fast_length)
        self.slow_ema = ExponentialMovingAverage(slow_length)
        self.signal_ema = ExponentialMovingAverage(signal_length)
        self.macd_value = 0.0
        self.signal_value = 0.0
        self.delta = 0.0
        self.previous_delta: float | None = None

    @property
    def initialized(self) -> bool:
        return (
            self.trend_ema.initialized
            and self.trend_sma.initialized
            and self.fast_ema.initialized
            and self.slow_ema.initialized
            and self.signal_ema.initialized
            and self.previous_delta is not None
        )

    def update_raw(self, close: float) -> None:
        self.trend_ema.update_raw(close)
        self.trend_sma.update_raw(close)
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

        self.macd_value = self.fast_ema.value - self.slow_ema.value
        self.signal_ema.update_raw(self.macd_value)
        self.signal_value = self.signal_ema.value
        next_delta = self.macd_value - self.signal_value
        if self.previous_delta is None:
            self.previous_delta = next_delta
        else:
            self.previous_delta = self.delta
        self.delta = next_delta

    def reset(self) -> None:
        self.trend_ema.reset()
        self.trend_sma.reset()
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.macd_value = 0.0
        self.signal_value = 0.0
        self.delta = 0.0
        self.previous_delta = None


class EmaMacdTrendReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ EMA and MACD trend-reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00224


class EmaMacdTrendReversal(Strategy):
    """Preserve the effective bar-based behavior of FMZ strategy 483508.

    The long entry goes only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (the source fixed 1 ETH maps to order_fraction 0.00186
    at leverage 10, from the median ETHUSDT daily close 1860.175 over 2026-05-22 to
    2026-08-20). The source never closes (its close call targets an unmatched ID), so an
    added ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches
    the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: EmaMacdTrendReversalConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("The fast length must be less than the slow length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signals = _SignalState(
            config.fast_length,
            config.slow_length,
            config.signal_length,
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
            self.signals.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self.signals.update_raw(bar.close.as_double())
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if not self.signals.initialized or self._has_exposure_or_pending_orders():
            return

        if entry_signal(
            self.signals.trend_ema.value,
            self.signals.trend_sma.value,
            self.signals.macd_value,
            self.signals.signal_value,
        ):
            self._enter_long(bar.close.as_double())

        # The source close call targets "MacdLE", while its entry uses another ID.
        # Pine therefore leaves the long open, so the computed close signal is not acted on.

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_exposure_or_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average entry price (completed bar)."""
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

    def _has_exposure_or_pending_orders(self) -> bool:
        return bool(
            self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
        self._exit_pending = False
