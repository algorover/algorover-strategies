from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-macd-quantitative-trading-strategy"


class _PineMacdDelta:
    """Calculate EMA spread minus its simple moving average."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._history: deque[float] = deque(maxlen=signal)
        self._signal = signal
        self.delta = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and len(self._history) == self._signal

    def update_raw(self, value: float) -> None:
        self._fast.update_raw(value)
        self._slow.update_raw(value)
        if not self._fast.initialized or not self._slow.initialized:
            return
        macd = float(self._fast.value) - float(self._slow.value)
        self._history.append(macd)
        if len(self._history) == self._signal:
            self.delta = macd - sum(self._history) / float(self._signal)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._history.clear()
        self.delta = 0.0


class _PineStochRsiD:
    """Calculate Pine Stoch RSI with consecutive SMA smoothing for K and D."""

    def __init__(self, rsi_length: int, stoch_length: int, smooth_k: int, smooth_d: int) -> None:
        self._rsi = RelativeStrengthIndex(rsi_length, ma_type=MovingAverageType.WILDER)
        self._rsi_values: deque[float] = deque(maxlen=stoch_length)
        self._stoch_values: deque[float] = deque(maxlen=smooth_k)
        self._k_values: deque[float] = deque(maxlen=smooth_d)
        self._smooth_k = smooth_k
        self._smooth_d = smooth_d
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._k_values) == self._smooth_d

    def update_raw(self, value: float) -> None:
        self._rsi.update_raw(value)
        if not self._rsi.initialized:
            return
        rsi_value = float(self._rsi.value)
        self._rsi_values.append(rsi_value)
        if len(self._rsi_values) < self._rsi_values.maxlen:
            return
        low = min(self._rsi_values)
        high = max(self._rsi_values)
        stoch = 0.0 if high == low else 100.0 * (rsi_value - low) / (high - low)
        self._stoch_values.append(stoch)
        if len(self._stoch_values) < self._smooth_k:
            return
        k = sum(self._stoch_values) / float(self._smooth_k)
        self._k_values.append(k)
        if len(self._k_values) == self._smooth_d:
            self.value = sum(self._k_values) / float(self._smooth_d)

    def reset(self) -> None:
        self._rsi.reset()
        self._rsi_values.clear()
        self._stoch_values.clear()
        self._k_values.clear()
        self.value = 0.0


def dual_macd_signals(
    *,
    delta: float,
    delta2: float,
    uptrend: float,
    downtrend: float,
    stoch_rsi_d: float,
    year: int,
    start_year: int,
) -> tuple[bool, bool]:
    """Return the source long and short entry conditions as a pair."""
    long_signal = delta > 0.0 and delta2 > 0.0 and uptrend > 1.0 and year >= start_year
    short_signal = (
        delta < 0.0
        and delta2 < 0.0
        and downtrend < 1.0
        and stoch_rsi_d > 20.0
        and year >= start_year
    )
    return long_signal, short_signal


class DualMacdQuantitativeTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd1_fast: PositiveInt = 10
    macd1_slow: PositiveInt = 22
    macd1_signal: PositiveInt = 9
    macd2_fast: PositiveInt = 21
    macd2_slow: PositiveInt = 45
    macd2_signal: PositiveInt = 20
    stoch_smooth_k: PositiveInt = 2
    stoch_smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 7
    stoch_length: PositiveInt = 8
    start_year: PositiveInt = 2018
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96


class DualMacdQuantitativeTradingStrategy(Strategy):
    """Dual MACD, price momentum, and Stoch RSI stance strategy.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite stance closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; the stopped side is not re-entered until a bar without that side's
    entry condition.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit, exit latch and same-side re-entry block after a stop.
    """

    def __init__(self, config: DualMacdQuantitativeTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.macd1_fast >= config.macd1_slow or config.macd2_fast >= config.macd2_slow:
            raise ValueError("MACD fast lengths must be less than slow lengths")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd1 = _PineMacdDelta(
            int(config.macd1_fast), int(config.macd1_slow), int(config.macd1_signal)
        )
        self._macd2 = _PineMacdDelta(
            int(config.macd2_fast), int(config.macd2_slow), int(config.macd2_signal)
        )
        self._stoch_rsi = _PineStochRsiD(
            int(config.rsi_length),
            int(config.stoch_length),
            int(config.stoch_smooth_k),
            int(config.stoch_smooth_d),
        )
        self._previous_close: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_signal = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_signal = 1 if is_long else -1
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_signal, short_signal = signals
        entry_signal = 1 if long_signal else -1 if short_signal else 0
        if self._blocked_signal:
            if entry_signal == self._blocked_signal:
                return
            self._blocked_signal = 0

        close = bar.close.as_double()
        if long_signal and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._macd1.update_raw(close)
        self._macd2.update_raw(bar.open.as_double())
        self._stoch_rsi.update_raw(close)
        previous = (self._previous_close, self._previous_high, self._previous_low)
        self._previous_close, self._previous_high, self._previous_low = close, high, low
        if (
            previous[0] is None
            or previous[1] is None
            or previous[2] is None
            or not self._macd1.initialized
            or not self._macd2.initialized
            or not self._stoch_rsi.initialized
        ):
            return None
        uptrend = (close + high) / (previous[0] + previous[1])
        downtrend = (close + low) / (previous[0] + previous[2])
        year = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).year
        signals = dual_macd_signals(
            delta=self._macd1.delta,
            delta2=self._macd2.delta,
            uptrend=uptrend,
            downtrend=downtrend,
            stoch_rsi_d=self._stoch_rsi.value,
            year=year,
            start_year=int(self.config.start_year),
        )
        return signals if trade else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd1.reset()
        self._macd2.reset()
        self._stoch_rsi.reset()
        self._previous_close = None
        self._previous_high = None
        self._previous_low = None
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_signal = 0
