from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "double-strong-indicators-strategy"


def _crossed_over(previous_value: float, previous_signal: float, value: float, signal: float) -> bool:
    return previous_value <= previous_signal and value > signal


def _crossed_under(previous_value: float, previous_signal: float, value: float, signal: float) -> bool:
    return previous_value >= previous_signal and value < signal


def _signal_flags(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    recent_rsi: Sequence[float],
    oversold: float,
    overbought: float,
) -> tuple[bool, bool]:
    """Return the FMZ entry and exit flags for the current completed bar."""
    was_oversold = any(value <= oversold for value in recent_rsi)
    was_overbought = any(value >= overbought for value in recent_rsi)
    enter_long = _crossed_over(previous_macd, previous_signal, macd, signal) and was_oversold
    close_long = _crossed_under(previous_macd, previous_signal, macd, signal) and was_overbought
    return enter_long, close_long


class DoubleStrongIndicatorsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma: PositiveInt = 12
    slow_ma: PositiveInt = 26
    signal_length: PositiveInt = 9
    rsi_oversold: PositiveFloat = 35.0
    rsi_overbought: PositiveFloat = 80.0
    rsi_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DoubleStrongIndicatorsStrategy(Strategy):
    """Trade the FMZ daily MACD crossover gated by recent RSI extremes.

    A bullish MACD-to-signal crossover opens a long position when RSI was at or
    below the oversold threshold during the current or previous five bars. A
    bearish crossover closes the long only when that six-bar RSI window reached
    the overbought threshold. The source defines no short entry, stop, or target.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` maps to ``order_fraction``).
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: DoubleStrongIndicatorsStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_ma >= config.slow_ma:
            raise ValueError("fast_ma must be less than slow_ma")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.rsi_overbought > 100.0:
            raise ValueError("rsi_overbought must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ma))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ma))
        self._signal_ema = ExponentialMovingAverage(int(config.signal_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._recent_rsi: deque[float] = deque(maxlen=6)
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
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
        signals = self._advance(bar)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending_orders():
            return
        enter_long, close_long = signals
        if close_long and is_long:
            self.close_all_positions(instrument_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter_long(bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        macd = float(self._fast_ema.value) - float(self._slow_ema.value)
        self._signal_ema.update_raw(macd)
        self._rsi.update_raw(close)

        if not (
            self._fast_ema.initialized
            and self._slow_ema.initialized
            and self._signal_ema.initialized
            and self._rsi.initialized
        ):
            return None

        signal = float(self._signal_ema.value)
        rsi = float(self._rsi.value) * 100.0
        self._recent_rsi.append(rsi)
        previous_macd = self._previous_macd
        previous_signal = self._previous_signal
        self._previous_macd = macd
        self._previous_signal = signal
        if previous_macd is None or previous_signal is None:
            return None

        return _signal_flags(
            previous_macd,
            previous_signal,
            macd,
            signal,
            tuple(self._recent_rsi),
            float(self.config.rsi_oversold),
            float(self.config.rsi_overbought),
        )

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

    def _has_pending_orders(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._order_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _order_quantity(self, price: float):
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
        self._exit_pending = False
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._signal_ema.reset()
        self._rsi.reset()
        self._recent_rsi.clear()
        self._previous_macd = None
        self._previous_signal = None
