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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-moving-average-bullish-quantitative-trading-strategy"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def long_entry_signal(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    close: float,
    sma: float,
) -> bool:
    """Return the source long-entry decision for one completed bar."""
    return (
        crossover(previous_macd, previous_signal, macd, signal)
        and macd > 0.0
        and close > sma
    )


def long_exit_signal(*, close: float, sma: float) -> bool:
    """Return the source long-exit decision for one completed bar."""
    return close < sma


class _SimpleMovingAverage:
    """Maintain a close-price SMA with PineScript-compatible readiness."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return sum(self.values) / len(self.values)

    def update_raw(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _Macd:
    """Calculate the source EMA-based MACD line and signal line."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdMovingAverageBullishStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD moving-average bullish strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    macd_short_length: PositiveInt = 12
    macd_long_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    sma_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.014672


class MacdMovingAverageBullishStrategy(Strategy):
    """Bar-based migration of the long-only FMZ strategy 444016.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy fixed 1 HYPE mapped to an
    order fraction at the benchmark-window median price). The source exits only on a
    close below the SMA; a percent stop from the actual average entry is added
    (restart-safe; a net position without a strategy position record is closed) and
    latches (cancel open orders, keep closing reduce-only) until actually flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, added average-entry
    percent stop and exit latch.
    """

    def __init__(self, config: MacdMovingAverageBullishStrategyConfig) -> None:
        super().__init__(config)
        if config.macd_short_length >= config.macd_long_length:
            raise ValueError("MACD short length must be less than MACD long length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.macd = _Macd(
            config.macd_short_length,
            config.macd_long_length,
            config.macd_signal_length,
        )
        self.sma = _SimpleMovingAverage(config.sma_length)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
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
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signals = self._process_bar(bar, trade=True)
        is_long = self._is_long()
        stop_hit = is_long and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None:
            return
        entry, exit_ = signals

        if is_long:
            if exit_ and not self._has_pending_orders():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending_orders():
            return
        if entry:
            self._enter_long(bar.close.as_double())

    def _stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return low * 100.0 <= avg * (100.0 - float(self.config.stop_loss_pct))

    def _process_bar(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self.macd.update_raw(close)
        self.sma.update_raw(close)
        if not self.macd.initialized or not self.sma.initialized:
            return None

        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or previous_macd is None or previous_signal is None:
            return None

        entry = long_entry_signal(
            previous_macd=previous_macd,
            previous_signal=previous_signal,
            macd=macd,
            signal=signal,
            close=close,
            sma=self.sma.value,
        )
        return entry, long_exit_signal(close=close, sma=self.sma.value)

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

    def _is_long(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return self._has_pending()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.macd.reset()
        self.sma.reset()
        self.previous_macd = None
        self.previous_signal = None
        self._exit_pending = False
