from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-momentum-breakout"


def _entry_signals(
    *,
    smoothed_rsi: float,
    previous_smoothed_rsi: float | None,
    threshold: float,
    fast_ma: float,
    converging_ma: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long regime, and short regime flags."""
    long_regime = smoothed_rsi > 50.0 + threshold
    short_regime = smoothed_rsi < 50.0 - threshold
    previous_long = previous_smoothed_rsi is not None and previous_smoothed_rsi > 50.0 + threshold
    previous_short = previous_smoothed_rsi is not None and previous_smoothed_rsi < 50.0 - threshold
    enter_long = long_regime and not previous_long and fast_ma > converging_ma
    enter_short = short_regime and not previous_short and fast_ma < converging_ma
    return enter_long, enter_short, long_regime, short_regime


def _initial_stop(*, long: bool, high: float, low: float, atr: float, multiplier: float) -> float:
    """Return the fixed Pine stop captured on the entry signal bar."""
    return low - atr * multiplier if long else high + atr * multiplier


@dataclass(frozen=True)
class _SignalResult:
    enter_long: bool
    enter_short: bool
    long_regime: bool
    short_regime: bool
    atr: float


class _DualMaState:
    """Incrementally reproduce the Pine calculations used by trading decisions."""

    def __init__(
        self,
        *,
        converging_length: int,
        increment: float,
        fast_length: int,
        rsi_period: int,
        rsi_smoothing: int,
        rsi_threshold: float,
        atr_period: int,
    ) -> None:
        self.converging_length = converging_length
        self.increment = increment
        self.fast_length = fast_length
        self.rsi_period = rsi_period
        self.rsi_smoothing = rsi_smoothing
        self.rsi_threshold = rsi_threshold
        self.atr_period = atr_period
        self._closes: deque[float] = deque(maxlen=converging_length)
        self._highs: deque[float] = deque(maxlen=converging_length)
        self._lows: deque[float] = deque(maxlen=converging_length)
        self._gains: deque[float] = deque(maxlen=rsi_period)
        self._losses: deque[float] = deque(maxlen=rsi_period)
        self._true_ranges: deque[float] = deque(maxlen=atr_period)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._ma: float | None = None
        self._fma: float | None = None
        self._alpha = 0.0
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._smoothed_rsi: float | None = None
        self._atr: float | None = None

    def update(self, *, high: float, low: float, close: float) -> _SignalResult | None:
        previous_ma = self._ma
        previous_fma = self._fma
        previous_alpha = self._alpha
        previous_rsi_ma = self._smoothed_rsi

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        upper = max(self._highs)
        lower = min(self._lows)
        initial_ma = (
            sum(self._closes) / self.converging_length
            if len(self._closes) == self.converging_length
            else None
        )
        crossed = False
        if previous_ma is not None and self._previous_close is not None:
            previous_delta = self._previous_close - previous_ma
            current_delta = close - previous_ma
            crossed = (current_delta > 0.0 and previous_delta <= 0.0) or (
                current_delta < 0.0 and previous_delta >= 0.0
            )

        if crossed:
            self._alpha = 2.0 / (self.converging_length + 1.0)
        elif (
            previous_ma is not None
            and close > previous_ma
            and self._previous_upper is not None
            and upper > self._previous_upper
        ):
            self._alpha = previous_alpha + 1.0 / self.increment
        elif (
            previous_ma is not None
            and close < previous_ma
            and self._previous_lower is not None
            and lower < self._previous_lower
        ):
            self._alpha = previous_alpha + 1.0 / self.increment
        else:
            self._alpha = previous_alpha

        if previous_ma is None:
            self._ma = initial_ma
        else:
            self._ma = previous_ma + previous_alpha * (close - previous_ma)

        if previous_fma is None:
            self._fma = close
        elif crossed:
            self._fma = (close + previous_fma) * 0.5
        elif self._ma is not None and close > self._ma:
            self._fma = max(close, previous_fma) + (close - previous_fma) / self.fast_length
        else:
            self._fma = min(close, previous_fma) + (close - previous_fma) / self.fast_length

        rsi = self._update_rsi(close)
        atr = self._update_atr(high, low, close)
        if rsi is not None:
            smoothing_alpha = 2.0 / (self.rsi_smoothing + 1.0)
            self._smoothed_rsi = (
                rsi
                if self._smoothed_rsi is None
                else smoothing_alpha * rsi + (1.0 - smoothing_alpha) * self._smoothed_rsi
            )

        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower
        if self._ma is None or self._fma is None or self._smoothed_rsi is None or atr is None:
            return None
        enter_long, enter_short, long_regime, short_regime = _entry_signals(
            smoothed_rsi=self._smoothed_rsi,
            previous_smoothed_rsi=previous_rsi_ma,
            threshold=self.rsi_threshold,
            fast_ma=self._fma,
            converging_ma=self._ma,
        )
        return _SignalResult(enter_long, enter_short, long_regime, short_regime, atr)

    def _update_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            return None
        change = close - self._previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.rsi_period:
                return None
            self._average_gain = sum(self._gains) / self.rsi_period
            self._average_loss = sum(self._losses) / self.rsi_period
        else:
            self._average_gain = (
                self._average_gain * (self.rsi_period - 1) + gain
            ) / self.rsi_period
            self._average_loss = (
                self._average_loss * (self.rsi_period - 1) + loss
            ) / self.rsi_period
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _update_atr(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) < self.atr_period:
                return None
            self._atr = sum(self._true_ranges) / self.atr_period
        else:
            self._atr = (self._atr * (self.atr_period - 1) + true_range) / self.atr_period
        return self._atr


class DualMaMomentumBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Signal parameters plus managed capital-fraction sizing.

    The legacy fixed ``order_quantity`` is replaced by
    ``initial_capital * leverage * order_fraction`` target opening notional,
    capped by Runtime current equity and existing exposure.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    converging_length: PositiveInt = 100
    increment: PositiveFloat = 10.0
    fast_length: PositiveInt = 10
    rsi_period: PositiveInt = 14
    rsi_smoothing: PositiveInt = 5
    rsi_threshold: PositiveFloat = 10.0
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 0.3
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0011


class DualMaMomentumBreakout(Strategy):
    """Converging MA and smoothed RSI threshold entries with fixed ATR stops.

    The implementation preserves FMZ 440504 signal direction and its one-time
    entry-bar stop capture. The Pine take-profit variables are intentionally not
    used because the source never submits them to ``strategy.exit``. After a restart a
    missing stop is rebuilt as ``avg_px_open -/+ atr_multiplier x ATR``; without a
    strategy position record, average price or ready ATR the position is latch-closed.
    """

    def __init__(self, config: DualMaMomentumBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.atr_multiplier <= 0.0:
            raise ValueError("atr_multiplier must be positive so the ATR stop stays a loss exit")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = _DualMaState(
            converging_length=int(config.converging_length),
            increment=float(config.increment),
            fast_length=int(config.fast_length),
            rsi_period=int(config.rsi_period),
            rsi_smoothing=int(config.rsi_smoothing),
            rsi_threshold=float(config.rsi_threshold),
            atr_period=int(config.atr_period),
        )
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._last_close = close
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and not self._exit_pending:
            self._restore_stop(is_long)

        if (is_long and self._long_stop is not None and low <= self._long_stop) or (
            is_short and self._short_stop is not None and high >= self._short_stop
        ):
            # Source behaviour: the stop bar does not advance the signal state.
            self._latch_risk_exit(True)
            return
        if self._exit_pending:
            # Also reached when a restart left no strategy record, entry price or ATR.
            self._advance(bar, trade=False)
            self._latch_risk_exit(is_long or is_short)
            return

        signal = self._advance(bar, trade=True)
        if signal is None or self._has_pending():
            return

        self._pending_reversal = None
        closing = False
        if signal.long_regime and is_short:
            self.close_all_positions(instrument_id, reduce_only=True)
            self._short_stop = None
            closing = True
        if signal.short_regime and is_long:
            self.close_all_positions(instrument_id, reduce_only=True)
            self._long_stop = None
            closing = True

        if signal.enter_long and not is_long:
            stop = _initial_stop(
                long=True, high=high, low=low, atr=signal.atr,
                multiplier=float(self.config.atr_multiplier),
            )
            self._open_or_defer(OrderSide.BUY, stop, closing, close)
        elif signal.enter_short and not is_short:
            stop = _initial_stop(
                long=False, high=high, low=low, atr=signal.atr,
                multiplier=float(self.config.atr_multiplier),
            )
            self._open_or_defer(OrderSide.SELL, stop, closing, close)

    def _open_or_defer(self, side: OrderSide, stop: float, closing: bool, price: float) -> None:
        """Open from flat now; after a reduce-only close, open only once actually flat."""
        if closing:
            self._pending_reversal = (side, stop)
            return
        self._pending_reversal = None
        self._enter_with_stop(side, stop, price)

    def _enter_with_stop(self, side: OrderSide, stop: float, price: float) -> None:
        if not self._enter(side, price):
            return
        if side == OrderSide.BUY:
            self._long_stop = stop
        else:
            self._short_stop = stop

    def _restore_stop(self, is_long: bool) -> None:
        """Rebuild a stop lost on restart from the cached average entry price.

        The entry-bar extreme is not recoverable, so the stop is ``avg_px_open -/+
        atr_multiplier x ATR`` with the current ATR. Without this strategy's position
        record, a usable average price or a ready ATR the risk-exit latch is armed.
        """
        if (self._long_stop if is_long else self._short_stop) is not None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        atr = self._state._atr
        if avg <= 0.0 or atr is None or atr <= 0.0:
            self._exit_pending = True
            self._pending_reversal = None
            return
        offset = atr * float(self.config.atr_multiplier)
        if is_long:
            self._long_stop = avg - offset
        else:
            self._short_stop = avg + offset

    def _latch_risk_exit(self, has_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self._long_stop = None
        self._short_stop = None
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        """Open a pending reversal once the reduce-only close has flattened the account."""
        pending = self._pending_reversal
        if pending is None or self._exit_pending or self._last_close is None:
            return
        instrument_id = self.config.instrument_id
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            return
        if self._has_pending():
            return
        self._pending_reversal = None
        self._enter_with_stop(pending[0], pending[1], self._last_close)

    def _advance(self, bar: Bar, *, trade: bool) -> _SignalResult | None:
        result = self._state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        return result if trade else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        return True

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

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._long_stop = None
        self._short_stop = None
        self._exit_pending = False
        self._pending_reversal = None
        self._last_close = None
