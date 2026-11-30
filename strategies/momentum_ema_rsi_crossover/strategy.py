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

STRATEGY_SLUG = "momentum-ema-rsi-crossover"


def is_long_entry_signal(
    close_price: float,
    previous_close: float,
    ema_value: float,
    previous_ema: float,
    rsi_value: float,
    buy_rsi_threshold: float,
) -> bool:
    """Return whether a completed bar matches the PineScript long entry."""
    crossed_above = close_price > ema_value and previous_close <= previous_ema
    return crossed_above and rsi_value > buy_rsi_threshold


def is_long_exit_signal(rsi_value: float, sell_rsi_threshold: float) -> bool:
    """Return whether a completed bar matches the PineScript position exit."""
    return rsi_value > sell_rsi_threshold


class _WilderRsi:
    """Calculate RSI with Wilder smoothing, matching PineScript ta.rsi."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_value: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        """Consume one close and expose the RSI after enough price changes."""
        if self.previous_value is None:
            self.previous_value = value
            return

        change = value - self.previous_value
        self.previous_value = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
            self.initialized = True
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

    def reset(self) -> None:
        """Restore the indicator to its initial state."""
        self.previous_value = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False


class MomentumEmaRsiCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the one-minute EMA and RSI momentum strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 450
    rsi_period: PositiveInt = 14
    buy_rsi_threshold: PositiveFloat = 67.0
    sell_rsi_threshold: PositiveFloat = 80.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000901


class MomentumEmaRsiCrossoverStrategy(Strategy):
    """Faithful bar-based migration of FMZ strategy 458232.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy fixed 1-unit order maps to ``order_fraction``). The source has no loss
    exit, so a ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is
    checked on every completed bar; it cancels open orders and closes reduce-only,
    latching until actually flat with nothing pending. A net position without a
    strategy position record, or an unexpected short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: MomentumEmaRsiCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.buy_rsi_threshold >= config.sell_rsi_threshold:
            raise ValueError("Buy RSI threshold must be below sell RSI threshold")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.rsi = _WilderRsi(config.rsi_period)
        self.previous_close: float | None = None
        self.previous_ema: float | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(bar.low.as_double()))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None:
            return
        enter_long, exit_long = signals
        if is_long:
            if exit_long:
                self.cancel_all_orders(trade_id)
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if enter_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        """Update indicators and return ``(long_entry, long_exit)`` once ready."""
        previous_close = self.previous_close
        previous_ema = self.previous_ema
        self._update_indicators(bar)
        if previous_close is None or previous_ema is None or not self._ready():
            return None
        return (
            is_long_entry_signal(
                bar.close.as_double(),
                previous_close,
                self.ema.value,
                previous_ema,
                self.rsi.value,
                self.config.buy_rsi_threshold,
            ),
            is_long_exit_signal(self.rsi.value, self.config.sell_rsi_threshold),
        )

    def _update_indicators(self, bar: Bar) -> None:
        close_price = bar.close.as_double()
        self.ema.update_raw(close_price)
        self.rsi.update_raw(close_price)
        self.previous_close = close_price
        self.previous_ema = self.ema.value

    def _ready(self) -> bool:
        return self.ema.initialized and self.rsi.initialized

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.rsi.reset()
        self.previous_close = None
        self.previous_ema = None
        self._exit_pending = False
