from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "dual-confirmation-macd-rsi"


def _ema_next(previous: float | None, value: float, period: int) -> float:
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


class _WilderRsi:
    """Calculate Pine-compatible RSI using Wilder's moving averages."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain = 0.0
        self._average_loss = 0.0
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
        if not self.initialized:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self._period:
                return
            self._average_gain = sum(self._gains) / self._period
            self._average_loss = sum(self._losses) / self._period
            self.initialized = True
        else:
            self._average_gain = (
                self._average_gain * (self._period - 1) + gain
            ) / self._period
            self._average_loss = (
                self._average_loss * (self._period - 1) + loss
            ) / self._period
        if self._average_loss == 0.0:
            self.value = 100.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)


class _Macd:
    """Track the MACD and signal EMAs plus their previous values."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast_period = fast
        self._slow_period = slow
        self._signal_period = signal
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self.macd = 0.0
        self.signal = 0.0
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None

    def update(self, close: float) -> None:
        self._fast_ema = _ema_next(self._fast_ema, close, self._fast_period)
        self._slow_ema = _ema_next(self._slow_ema, close, self._slow_period)
        current_macd = self._fast_ema - self._slow_ema
        current_signal = _ema_next(self._signal_ema, current_macd, self._signal_period)
        self.previous_macd = self.macd if self._signal_ema is not None else None
        self.previous_signal = self.signal if self._signal_ema is not None else None
        self.macd = current_macd
        self.signal = current_signal
        self._signal_ema = current_signal


class _RollingSma:
    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)
        self._period = period
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self._period

    def update(self, value: float) -> None:
        self._values.append(value)
        self.value = sum(self._values) / len(self._values)


def _entry_signals(
    *,
    open_price: float,
    close: float,
    previous_open: float,
    previous_close: float,
    two_bars_ago_open: float,
    two_bars_ago_close: float,
    macd: float,
    signal: float,
    previous_macd: float,
    previous_signal: float,
    rsi: float,
    volume: float,
    volume_average: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> tuple[bool, bool, bool, bool]:
    """Return buy, sell, bullish-body-cross and bearish-body-cross flags."""
    bullish_body_cross = close > open_price and previous_close <= previous_open
    bearish_body_cross = close < open_price and previous_close >= previous_open
    previous_bullish_cross = (
        previous_close > previous_open and two_bars_ago_close <= two_bars_ago_open
    )
    previous_bearish_cross = (
        previous_close < previous_open and two_bars_ago_close >= two_bars_ago_open
    )
    macd_buy = (
        macd > signal
        and previous_macd <= previous_signal
        and rsi <= rsi_overbought
    )
    macd_sell = (
        macd < signal
        and previous_macd >= previous_signal
        and rsi >= rsi_oversold
    )
    volume_confirmed = volume > volume_average
    should_buy = (
        bullish_body_cross
        and not previous_bullish_cross
        and macd_buy
        and volume_confirmed
    )
    should_sell = (
        bearish_body_cross
        and not previous_bearish_cross
        and macd_sell
        and volume_confirmed
    )
    return should_buy, should_sell, bullish_body_cross, bearish_body_cross


class DualConfirmationMacdRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 5
    macd_slow_length: PositiveInt = 13
    macd_signal_length: PositiveInt = 5
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    volume_sma_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class DualConfirmationMacdRsi(Strategy):
    """MACD and RSI dual-confirmation entries with candle-body exits.

    FMZ strategy 442019 trades one-hour bars. A body-direction crossover,
    simultaneous MACD crossover, RSI boundary filter, and above-average volume
    enter a position. A later matching body crossover closes that entry ID.

    Strategy Refactor V3 (2026-09-25): openings are sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``trade_size``). A reversal closes the open position reduce-only first and opens the
    new side only in ``on_position_closed`` once flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualConfirmationMacdRsiConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _Macd(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._volume_average = _RollingSma(int(config.volume_sma_length))
        self._body_history: deque[tuple[float, float]] = deque(maxlen=2)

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()):
            return
        if signals is None or self._has_pending():
            return
        should_buy, should_sell, bullish_cross, bearish_cross = signals
        instrument_id = self.config.instrument_id
        was_long = self.portfolio.is_net_long(instrument_id)
        was_short = self.portfolio.is_net_short(instrument_id)

        if was_long and bullish_cross:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if was_short and bearish_cross:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if should_buy and not was_long:
            self._open(OrderSide.BUY, bar.close.as_double())
        elif should_sell and not was_short:
            self._open(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._macd.update(close)
        self._rsi.update(close)
        self._volume_average.update(volume)
        if (
            len(self._body_history) < 2
            or self._macd.previous_macd is None
            or self._macd.previous_signal is None
            or not self._rsi.initialized
            or not self._volume_average.initialized
        ):
            self._body_history.append((open_price, close))
            return None
        two_bars_ago, previous = self._body_history[0], self._body_history[1]
        result = _entry_signals(
            open_price=open_price,
            close=close,
            previous_open=previous[0],
            previous_close=previous[1],
            two_bars_ago_open=two_bars_ago[0],
            two_bars_ago_close=two_bars_ago[1],
            macd=self._macd.macd,
            signal=self._macd.signal,
            previous_macd=self._macd.previous_macd,
            previous_signal=self._macd.previous_signal,
            rsi=self._rsi.value,
            volume=volume,
            volume_average=self._volume_average.value,
            rsi_overbought=float(self.config.rsi_overbought),
            rsi_oversold=float(self.config.rsi_oversold),
        )
        self._body_history.append((open_price, close))
        return result

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry deferred."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._macd = _Macd(
            int(self.config.macd_fast_length),
            int(self.config.macd_slow_length),
            int(self.config.macd_signal_length),
        )
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._volume_average = _RollingSma(int(self.config.volume_sma_length))
        self._body_history.clear()
