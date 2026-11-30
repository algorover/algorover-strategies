from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


EntrySource = Literal["ema", "rsi"]
STRATEGY_SLUG = "dual-ema-rsi-combination"


class _WilderRsi:
    """Calculate TradingView-style RSI using Wilder's moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return None
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period

        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = None


class DualEmaRsiCombinationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 34
    rsi_period: PositiveInt = 14
    rsi_low_window: PositiveInt = 3
    rsi_entry_lookback: PositiveInt = 3
    oversold_low: PositiveFloat = 29.0
    oversold_recovery: PositiveFloat = 30.0
    rsi_high_window: PositiveInt = 5
    overbought_level: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualEmaRsiCombination(Strategy):
    """Long-only dual EMA-band and RSI strategy from FMZ strategy 433019.

    The source uses separate Pine entry IDs with pyramiding limited to one. This
    port records whether EMA or RSI opened the net position and applies only the
    matching close rule. Signals are evaluated once per completed daily bar.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; a single long position is held at a time. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    low breaches the percentage below the actual average entry price, then latches (cancel
    open orders, keep closing) until flat with nothing pending; no entry runs on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: DualEmaRsiCombinationConfig) -> None:
        super().__init__(config)
        if config.oversold_low >= config.oversold_recovery:
            raise ValueError("oversold_low must be less than oversold_recovery")
        if config.oversold_recovery >= config.overbought_level:
            raise ValueError("oversold_recovery must be less than overbought_level")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_high = ExponentialMovingAverage(int(config.ema_period))
        self._ema_low = ExponentialMovingAverage(int(config.ema_period))
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._closes: deque[float] = deque(
            maxlen=max(3, int(config.rsi_entry_lookback) + 1),
        )
        self._rsi_values: deque[float] = deque(
            maxlen=max(
                int(config.rsi_low_window),
                int(config.rsi_high_window),
                int(config.rsi_entry_lookback) + 1,
            ),
        )
        self._entry_source: EntrySource | None = None
        self._exit_pending = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: an unexpected net short is closed rather than netted by a new buy.
        stop_hit = in_position and (is_short or self._stop_hit(bar.low.as_double()))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        ema_entry, ema_exit, rsi_entry, rsi_exit = signals

        if is_long:
            should_exit = (
                self._entry_source == "ema" and ema_exit
            ) or (
                self._entry_source == "rsi" and rsi_exit
            )
            if should_exit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # Clear the source only after the portfolio confirms that the close filled.
        self._entry_source = None
        close = bar.close.as_double()
        if ema_entry:
            self._enter(close, "ema")
        elif rsi_entry:
            self._enter(close, "rsi")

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
        self._entry_source = None
        return False

    def _stop_hit(self, low: float) -> bool:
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

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema_high.update_raw(high)
        self._ema_low.update_raw(low)
        current_rsi = self._rsi.update(close)
        self._closes.append(close)
        if current_rsi is not None:
            self._rsi_values.append(current_rsi)

        if not self._ema_high.initialized or not self._ema_low.initialized:
            return None
        if current_rsi is None:
            return None

        ema_entry = self._ema_entry_signal(close)
        ema_exit = self._ema_exit_signal(close)
        rsi_entry = self._rsi_entry_signal(current_rsi)
        rsi_exit = self._rsi_exit_signal(current_rsi)
        return ema_entry, ema_exit, rsi_entry, rsi_exit

    def _ema_entry_signal(self, close: float) -> bool:
        if len(self._closes) < 3:
            return False
        ema_high = float(self._ema_high.value)
        return close > ema_high and self._closes[-3] > ema_high

    def _ema_exit_signal(self, close: float) -> bool:
        if len(self._closes) < 3:
            return False
        ema_low = float(self._ema_low.value)
        return close < ema_low and self._closes[-3] < ema_low

    def _rsi_entry_signal(self, current_rsi: float) -> bool:
        low_window = int(self.config.rsi_low_window)
        lookback = int(self.config.rsi_entry_lookback)
        if len(self._rsi_values) < max(low_window, lookback + 1):
            return False
        recent_low = min(list(self._rsi_values)[-low_window:])
        return (
            recent_low < float(self.config.oversold_low)
            and current_rsi > self._rsi_values[-(lookback + 1)]
            and current_rsi > float(self.config.oversold_recovery)
        )

    def _rsi_exit_signal(self, current_rsi: float) -> bool:
        high_window = int(self.config.rsi_high_window)
        if len(self._rsi_values) < high_window:
            return False
        recent_high = max(list(self._rsi_values)[-high_window:])
        return (
            recent_high > float(self.config.overbought_level)
            and current_rsi < float(self.config.overbought_level)
        )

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

    def _enter(self, price: float, source: EntrySource) -> None:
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
        self._entry_source = source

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
        self._ema_high.reset()
        self._ema_low.reset()
        self._rsi.reset()
        self._closes.clear()
        self._rsi_values.clear()
        self._entry_source = None
        self._exit_pending = False
