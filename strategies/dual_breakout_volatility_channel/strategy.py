from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-breakout-volatility-channel"


class _PineRma:
    """Wilder moving average with Pine-compatible SMA seeding."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._pending.append(value)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


class _PineDmi:
    """Directional movement values used by the source entry filter."""

    def __init__(self, length: int) -> None:
        self._tr_rma = _PineRma(length)
        self._plus_rma = _PineRma(length)
        self._minus_rma = _PineRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return
        assert self._prev_low is not None
        assert self._prev_close is not None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        smoothed_range = self._tr_rma.update(true_range)
        smoothed_plus = self._plus_rma.update(plus_dm)
        smoothed_minus = self._minus_rma.update(minus_dm)
        if (
            smoothed_range is None
            or smoothed_plus is None
            or smoothed_minus is None
            or smoothed_range == 0.0
        ):
            return
        self.plus_di = 100.0 * smoothed_plus / smoothed_range
        self.minus_di = 100.0 * smoothed_minus / smoothed_range
        self.initialized = True

    def reset(self) -> None:
        self._tr_rma.reset()
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.initialized = False


def ema_next(previous: float | None, value: float, period: int) -> float:
    """Advance an EMA using the recurrence used by Pine after its seed."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def breakout_signal(
    *,
    open_price: float,
    close: float,
    lower: float,
    upper: float,
    ema: float,
    sma: float,
    plus_di: float,
    minus_di: float,
    benchmark: float,
) -> tuple[bool, bool]:
    """Return the raw breakout and the trend-gated long entry signal."""
    raw_breakout = (
        open_price > lower
        and open_price < upper
        and close > upper
        and plus_di > minus_di
        and plus_di > benchmark
    )
    return raw_breakout, raw_breakout and ema > sma


@dataclass(frozen=True)
class _SignalState:
    lower: float
    upper: float
    raw_breakout: bool
    entry_long: bool


class DualBreakoutVolatilityChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_period: PositiveInt = 46
    keltner_length: PositiveInt = 81
    keltner_multiplier: PositiveFloat = 2.5
    use_true_range: bool = True
    di_length: PositiveInt = 19
    dmi_benchmark: PositiveFloat = 27.0
    take_profit_1_pct: PositiveFloat = 4.5
    take_profit_1_fraction: PositiveFloat = 0.15
    take_profit_2_pct: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualBreakoutVolatilityChannel(Strategy):
    """Hourly long-only Keltner breakout with ribbon and DMI confirmation.

    The source title says dual breakout, but its executable rules only submit
    long orders. The stop follows the close of the most recent raw breakout,
    matching Pine ``valuewhen`` behavior even when the trend gate blocks entry.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source stop, lower-band exit and second take-profit now
    latch: cancel open orders and keep closing reduce-only until actually flat with nothing
    pending, with no entry on that path. When no signal stop is known (for example after
    a restart) the stop falls back to ``stop_loss_pct`` below the actual average entry.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, exit latch and
    average-entry stop fallback.
    """

    def __init__(self, config: DualBreakoutVolatilityChannelConfig) -> None:
        super().__init__(config)
        if config.take_profit_1_fraction > 1.0:
            raise ValueError("take_profit_1_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._keltner_mid = SimpleMovingAverage(int(config.keltner_length))
        self._range_ma = SimpleMovingAverage(int(config.keltner_length))
        self._ribbon_sma = SimpleMovingAverage(int(config.ribbon_period))
        self._dmi = _PineDmi(int(config.di_length))
        self._ema: float | None = None
        self._previous_close: float | None = None
        self._signal_stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_done = False
        self._exit_pending = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if state is None:
            if is_long and self._stop_breached(low):
                self._reset_position_state()
                self._latch_exit(True)
            return

        if state.raw_breakout:
            self._signal_stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)

        if is_long:
            self._refresh_take_profit_prices()
            if close < state.lower or self._stop_breached(low):
                self._reset_position_state()
                self._latch_exit(True)
                return
            if not self._tp1_done and self._tp1_price > 0.0 and high >= self._tp1_price:
                self._partial_close(float(self.config.take_profit_1_fraction))
                self._tp1_done = True
            if self._tp2_price > 0.0 and high >= self._tp2_price:
                self._reset_position_state()
                self._latch_exit(True)
                return

        if self._has_pending():
            return
        if state.entry_long and not is_long:
            self._enter(close)
            self._signal_stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            self._tp1_done = False

    def _stop_breached(self, low: float) -> bool:
        """Source signal stop; falls back to the actual average entry when unknown."""
        if self._signal_stop_price > 0.0:
            return low < self._signal_stop_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar) -> _SignalState | None:
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        bar_range = high - low
        if self.config.use_true_range and self._previous_close is not None:
            bar_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        self._keltner_mid.update_raw(close)
        self._range_ma.update_raw(bar_range)
        self._ribbon_sma.update_raw(close)
        self._dmi.update(high, low, close)
        self._ema = ema_next(self._ema, close, int(self.config.ribbon_period))
        if (
            not self._keltner_mid.initialized
            or not self._range_ma.initialized
            or not self._ribbon_sma.initialized
            or not self._dmi.initialized
            or self._ema is None
        ):
            return None

        middle = float(self._keltner_mid.value)
        range_average = float(self._range_ma.value)
        multiplier = float(self.config.keltner_multiplier)
        upper = middle + range_average * multiplier
        lower = middle - range_average * multiplier
        raw_breakout, entry_long = breakout_signal(
            open_price=open_price,
            close=close,
            lower=lower,
            upper=upper,
            ema=self._ema,
            sma=float(self._ribbon_sma.value),
            plus_di=self._dmi.plus_di,
            minus_di=self._dmi.minus_di,
            benchmark=float(self.config.dmi_benchmark),
        )
        return _SignalState(lower, upper, raw_breakout, entry_long)

    def _refresh_take_profit_prices(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        average_price = float(positions[0].avg_px_open)
        self._tp1_price = average_price * (
            1.0 + float(self.config.take_profit_1_pct) / 100.0
        )
        self._tp2_price = average_price * (
            1.0 + float(self.config.take_profit_2_pct) / 100.0
        )

    def _partial_close(self, fraction: float) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions or self.instrument is None:
            return
        raw_quantity = float(positions[0].quantity) * fraction
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        if quantity is None or quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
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

    def _reset_position_state(self) -> None:
        self._signal_stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_done = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._keltner_mid.reset()
        self._range_ma.reset()
        self._ribbon_sma.reset()
        self._dmi.reset()
        self._ema = None
        self._previous_close = None
        self._reset_position_state()
        self._exit_pending = False
