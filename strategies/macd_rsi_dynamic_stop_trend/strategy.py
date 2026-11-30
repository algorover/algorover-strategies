from __future__ import annotations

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


STRATEGY_SLUG = "macd-rsi-dynamic-stop-trend"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def signal_action(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> str | None:
    """Return the FMZ entry direction for a completed bar, if any."""
    if crossover(previous_macd, previous_signal, macd, signal) and rsi <= rsi_oversold:
        return "LONG"
    if crossunder(previous_macd, previous_signal, macd, signal) and rsi >= rsi_overbought:
        return "SHORT"
    return None


def stop_action(
    position_side: str,
    close: float,
    entry_reference: float | None,
    stop_loss_percent: float,
) -> bool:
    """Return whether the completed-bar close breaches the FMZ stop price."""
    if entry_reference is None:
        return False
    fraction = stop_loss_percent / 100.0
    if position_side == "LONG":
        return close < entry_reference * (1.0 - fraction)
    if position_side == "SHORT":
        return close > entry_reference * (1.0 + fraction)
    return False


class _Macd:
    """Calculate EMA-based MACD using a verified repository indicator call pattern."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class _Rsi:
    """Calculate PineScript-style RSI with Wilder moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.average_gain is not None and self.average_loss is not None

    def update_raw(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            assert self.average_gain is not None and self.average_loss is not None
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        self.value = self._value()

    def _value(self) -> float:
        """Return RSI from the current Wilder averages, including flat series."""
        assert self.average_gain is not None and self.average_loss is not None
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        if self.average_gain == 0.0:
            return 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = 0.0


class MacdRsiDynamicStopTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the MACD and RSI trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 59.0
    rsi_oversold: PositiveFloat = 40.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stop_loss_percent: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 300.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class MacdRsiDynamicStopTrend(Strategy):
    """Bar-based migration of FMZ strategy 482891.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    ten-percent account-balance size, doubled on reversal). An opposite signal closes
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending. The source close-based stop from the latest qualifying signal close is kept;
    after a restart without that reference it uses the actual average entry, and a net
    position without a strategy position record is closed. Stops latch until flat with
    nothing pending.
    """

    def __init__(self, config: MacdRsiDynamicStopTrendConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("RSI oversold threshold must be less than overbought threshold")
        if config.rsi_overbought > 100.0:
            raise ValueError("RSI overbought threshold must not exceed 100")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("Stop loss percent must be at least 0.1 and below 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.macd = _Macd(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.rsi = _Rsi(config.rsi_length)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.entry_reference: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        action = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if action is not None:
            # Pine updates its stop reference on every qualifying entry signal.
            self.entry_reference = close
        if action == "LONG" and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
            return
        if action == "SHORT" and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
            return

        if (is_long or is_short) and self._risk_exit_hit(close, close, is_long=is_long):
            self._latch_exit(True)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        close = bar.close.as_double()
        self.macd.update_raw(close)
        self.rsi.update_raw(close)
        if not self.macd.initialized or not self.rsi.initialized:
            return None

        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or previous_macd is None or previous_signal is None:
            return None
        return signal_action(
            previous_macd,
            previous_signal,
            macd,
            signal,
            self.rsi.value,
            self.config.rsi_overbought,
            self.config.rsi_oversold,
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source close-based stop; high/low are the completed-bar close here."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        reference = self.entry_reference
        if reference is None:
            # Restart without the signal reference: rebuild from the actual average entry.
            reference = float(positions[0].avg_px_open)
            if reference <= 0.0:
                return True
        return stop_action(
            "LONG" if is_long else "SHORT", low if is_long else high, reference,
            self.config.stop_loss_percent,
        )

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.macd.reset()
        self.rsi.reset()
        self.previous_macd = None
        self.previous_signal = None
        self.entry_reference = None
        self._exit_pending = False
        self._deferred_entry = None
