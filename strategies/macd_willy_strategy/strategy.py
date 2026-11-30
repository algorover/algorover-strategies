from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "macd-willy-strategy"


def signal_action(
    *,
    position: str,
    close: float,
    ema: float,
    histogram: float,
    williams_fast: float,
    williams_slow: float,
) -> str | None:
    """Return LONG, SHORT, FLAT, or no action for one completed source bar."""
    if close > ema and histogram > 0.0 and williams_fast > williams_slow:
        return "LONG" if position != "LONG" else None
    if close < ema and histogram < 0.0 and williams_fast < williams_slow:
        return "SHORT" if position != "SHORT" else None
    if position == "LONG" and histogram < 0.0 and williams_fast < williams_slow:
        return "FLAT" if williams_fast < -20.0 else None
    if position == "SHORT" and histogram > 0.0 and williams_fast > williams_slow:
        return "FLAT" if williams_fast > -80.0 else None
    return None


class _MovingAverage:
    """Reproduce a selectable PineScript SMA or EMA."""

    def __init__(self, period: int, *, simple: bool) -> None:
        self.period = period
        self.simple = simple
        self.values: deque[float] = deque(maxlen=period)
        self.ema = ExponentialMovingAverage(period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period if self.simple else self.ema.initialized

    @property
    def value(self) -> float:
        if self.simple:
            return sum(self.values) / len(self.values)
        return self.ema.value

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        if not self.simple:
            self.ema.update_raw(value)

    def reset(self) -> None:
        self.values.clear()
        self.ema.reset()


class _Macd:
    """Reproduce PineScript MACD with independently selectable average types."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        *,
        simple_source: bool,
        simple_signal: bool,
    ) -> None:
        self.fast = _MovingAverage(fast_period, simple=simple_source)
        self.slow = _MovingAverage(slow_period, simple=simple_source)
        self.signal = _MovingAverage(signal_period, simple=simple_signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def histogram(self) -> float:
        return self.line - self.signal.value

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


class _WeightedMovingAverage:
    """Calculate PineScript-style linearly weighted moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        denominator = self.period * (self.period + 1) / 2
        return sum(weight * value for weight, value in enumerate(self.values, 1)) / denominator

    def update_raw(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _WilliamsR:
    """Calculate Williams percent range and its fast WMA and slow EMA lines."""

    def __init__(self, period: int, fast_period: int, slow_period: int) -> None:
        self.highs: deque[float] = deque(maxlen=period)
        self.lows: deque[float] = deque(maxlen=period)
        self.fast = _WeightedMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized

    def update(self, high: float, low: float, close: float) -> None:
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.highs.maxlen:
            return
        highest = max(self.highs)
        lowest = min(self.lows)
        if highest == lowest:
            return
        value = 100.0 * (close - highest) / (highest - lowest)
        self.fast.update_raw(value)
        self.slow.update_raw(value)

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.fast.reset()
        self.slow.reset()


class MacdWillyStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the MACD, EMA, and Williams percent range strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    simple_oscillator: bool = False
    simple_signal: bool = False
    williams_length: PositiveInt = 34
    williams_fast_length: PositiveInt = 5
    williams_slow_length: PositiveInt = 13
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0078


class MacdWillyStrategy(Strategy):
    """Bar-based migration of FMZ strategy 362012.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy fixed 1-unit order maps to
    ``order_fraction``). A reversal closes the old side reduce-only first and opens the
    new side only from ``on_position_closed`` once flat with no pending orders. The
    source has no loss exit, so a ``stop_loss_pct`` stop from the actual average fill
    (``avg_px_open``) is checked on every completed bar; it cancels open orders and
    closes reduce-only, latching until actually flat with nothing pending. A net
    position without a strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, avg_px_open stop and exit latch.
    """

    def __init__(self, config: MacdWillyStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.macd = _Macd(
            config.fast_length,
            config.slow_length,
            config.signal_smoothing,
            simple_source=config.simple_oscillator,
            simple_signal=config.simple_signal,
        )
        self.williams = _WilliamsR(
            config.williams_length,
            config.williams_fast_length,
            config.williams_slow_length,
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _advance(self, bar: Bar) -> tuple[float, float, float, float] | None:
        close = bar.close.as_double()
        self.ema.update_raw(close)
        self.macd.update_raw(close)
        self.williams.update(bar.high.as_double(), bar.low.as_double(), close)
        if not self._indicators_initialized():
            return None
        return (
            self.ema.value,
            self.macd.histogram,
            self.williams.fast.value,
            self.williams.slow.value,
        )

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        indicators = self._advance(bar)
        if not trade:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if indicators is None or self._has_pending():
            return
        close = bar.close.as_double()
        position = "LONG" if is_long else "SHORT" if is_short else "FLAT"
        ema, histogram, williams_fast, williams_slow = indicators
        action = signal_action(
            position=position,
            close=close,
            ema=ema,
            histogram=histogram,
            williams_fast=williams_fast,
            williams_slow=williams_slow,
        )
        if action == "FLAT":
            self.close_all_positions(trade_id, reduce_only=True)
        elif action in ("LONG", "SHORT"):
            side = OrderSide.BUY if action == "LONG" else OrderSide.SELL
            if in_position:
                # Close first; the new side opens only once flat (on_position_closed).
                self._deferred_entry = (side, close)
                self.close_all_positions(trade_id, reduce_only=True)
            else:
                self._enter(side, close)

    def _indicators_initialized(self) -> bool:
        return self.ema.initialized and self.macd.initialized and self.williams.initialized

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
        if self._has_pending():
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.macd.reset()
        self.williams.reset()
        self._exit_pending = False
        self._deferred_entry = None
