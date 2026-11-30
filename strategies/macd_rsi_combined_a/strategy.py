from __future__ import annotations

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-rsi-combined-a"


class _WilderRsi:
    """Incremental Wilder RSI matching Pine Script ``ta.rsi`` smoothing."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._average_gain = 0.0
        self._average_loss = 0.0
        self._previous: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._previous is None:
            self._previous = close
            return

        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1

        if self._count <= self._period:
            self._average_gain += gain
            self._average_loss += loss
            if self._count == self._period:
                self._average_gain /= self._period
                self._average_loss /= self._period
                self.initialized = True
                self._set_value()
            return

        self._average_gain = (
            self._average_gain * (self._period - 1) + gain
        ) / self._period
        self._average_loss = (
            self._average_loss * (self._period - 1) + loss
        ) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._average_loss == 0.0:
            self.value = 100.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)


class _MacdEmaSignal:
    """Incremental EMA MACD line and its EMA signal line."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.macd = 0.0
        self.signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return

        self.macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.macd)
        if not self._signal.initialized:
            return

        self.signal = float(self._signal.value)
        self.initialized = True


def _macd_rsi_signal(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    rsi: float,
) -> tuple[bool, bool]:
    """Return the Pine-compatible long entry and long exit signals."""

    crossed_above = previous_macd <= previous_signal and macd > signal
    crossed_below = previous_macd >= previous_signal and macd < signal
    return crossed_above and rsi < 40.0, crossed_below and rsi > 60.0


class MacdRsiCombinedAConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 5
    macd_slow_length: PositiveInt = 35
    macd_signal_smoothing: PositiveInt = 5
    rsi_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class MacdRsiCombinedA(Strategy):
    """Long-only MACD crossover strategy confirmed by RSI extremes.

    This is a bar-close port of FMZ strategy 442013. A MACD cross above its
    signal enters long only when RSI is below 40. A MACD cross below its signal
    closes the long only when RSI is above 60. The source has no short entries,
    stop loss, or take-profit rule.

    Managed runtime contract: one long position, entries only when flat with no pending
    orders; openings go only through the shared capital-fraction decision with the
    Runtime exposure snapshot (replaces balance-based sizing). Because the source has no
    loss exit, a ``stop_loss_pct`` stop from the actual average fill is checked on
    completed bar lows (restart-safe: read from the cached position); a net position
    without a strategy position record is closed. Every exit latches: cancel open
    orders, keep closing reduce-only until actually flat with nothing pending; no entry
    meanwhile.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, actual-fill stop and exit
    latch.
    """

    def __init__(self, config: MacdRsiCombinedAConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._reset_indicators()
        self._exit_pending = False
        self._deferred_entry = None

    def _reset_indicators(self) -> None:
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._macd = _MacdEmaSignal(
            int(self.config.macd_fast_length),
            int(self.config.macd_slow_length),
            int(self.config.macd_signal_smoothing),
        )
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._advance(bar.close.as_double())
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        signal_exit = is_long and signals is not None and signals[1]
        if self._exit_pending or stop_hit or signal_exit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or self._has_pending():
            return

        enter_long, _exit_long = signals
        if enter_long and not in_position:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, close: float) -> tuple[bool, bool] | None:
        self._rsi.update(close)
        self._macd.update(close)
        if not self._rsi.initialized or not self._macd.initialized:
            return None

        if self._previous_macd is None or self._previous_signal is None:
            self._previous_macd = self._macd.macd
            self._previous_signal = self._macd.signal
            return None

        result = _macd_rsi_signal(
            self._previous_macd,
            self._previous_signal,
            self._macd.macd,
            self._macd.signal,
            self._rsi.value,
        )
        self._previous_macd = self._macd.macd
        self._previous_signal = self._macd.signal
        return result

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._reset_indicators()
        self._exit_pending = False
        self._deferred_entry = None
