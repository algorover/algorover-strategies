from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-rsi-combined-long-term-trading-strategy"


def bars_since(previous: int | None, condition: bool) -> int | None:
    """Return PineScript-compatible bars since the most recent true condition."""
    if condition:
        return 0
    if previous is None:
        return None
    return previous + 1


def signal_direction(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    bars_since_oversold: int | None,
    bars_since_overbought: int | None,
    enable_long: bool,
    enable_short: bool,
) -> OrderSide | None:
    """Return the enabled FMZ entry direction for a completed bar."""
    crossed_up = previous_macd <= previous_signal and macd > signal
    recently_oversold = bars_since_oversold is not None and bars_since_oversold <= 10
    if enable_long and recently_oversold and crossed_up:
        return OrderSide.BUY

    crossed_down = previous_macd >= previous_signal and macd < signal
    recently_overbought = bars_since_overbought is not None and bars_since_overbought <= 10
    if enable_short and recently_overbought and crossed_down:
        return OrderSide.SELL
    return None


def protective_prices(
    entry_price: float,
    side: OrderSide,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices as a ``(tp, sl)`` tuple."""
    if side == OrderSide.BUY:
        return (
            entry_price * (1.0 + take_profit_pct / 100.0),
            entry_price * (1.0 - stop_loss_pct / 100.0),
        )
    return (
        entry_price * (1.0 - take_profit_pct / 100.0),
        entry_price * (1.0 + stop_loss_pct / 100.0),
    )


class _WilderRsi:
    """Calculate RSI with Wilder smoothing, matching PineScript ``ta.rsi``."""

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
        self.previous_value = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False


class _Macd:
    """Calculate MACD line and signal values from exponential averages."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal_average = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal_average.initialized

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal_average.update_raw(self.line)
        self.signal = self.signal_average.value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal_average.reset()
        self.line = 0.0
        self.signal = 0.0


class MacdRsiCombinedLongTermStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the hourly MACD and RSI reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    enable_long: bool = True
    enable_short: bool = True
    long_stop_loss_pct: float = 50.0
    long_take_profit_pct: float = 50.0
    short_stop_loss_pct: float = 50.0
    short_take_profit_pct: float = 50.0
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    rsi_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.1e-05
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class MacdRsiCombinedLongTermStrategy(Strategy):
    """Faithful bar-based migration of FMZ strategy 449815.

    Managed runtime contract: one position, entries only when flat with no pending
    orders; the bracket entry leg goes only through the shared capital-fraction decision
    with the Runtime exposure snapshot (replaces the source fixed quantity of 1
    contract). The source bracket keeps its reduce-only take-profit and stop-loss legs.
    After a restart, an open position without a resting reduce-only stop gets the stop
    rebuilt from the cached position's actual average entry; if that level is already
    breached, or the position has no strategy record, it is closed. An opposite signal
    closes the position (no same-bar reversal). Every exit latches: cancel open orders,
    keep closing reduce-only until actually flat with nothing pending; no entry meanwhile.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart stop rebuild and
    exit latch.
    """

    def __init__(self, config: MacdRsiCombinedLongTermStrategyConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than MACD slow length")
        for value in (config.long_take_profit_pct, config.short_take_profit_pct):
            if value < 0.0:
                raise ValueError("Take-profit percentages must be non-negative")
        for value in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= value < 100.0:
                raise ValueError("Stop-loss percentages must be in [0.1, 100)")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.rsi = _WilderRsi(config.rsi_length)
        self.macd = _Macd(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.bars_since_oversold: int | None = None
        self.bars_since_overbought: int | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        side = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        close = bar.close.as_double()
        unprotected = (
            in_position
            and not self._exit_pending
            and not self._ensure_stop(close, is_long=is_long)
        )
        opposite = side is not None and (
            (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long)
        )
        if self._exit_pending or unprotected or opposite:
            if self._latch_exit(in_position):
                return
            in_position = False
        if side is None:
            return
        if not in_position and not self._has_pending():
            self._submit_entry(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> OrderSide | None:
        previous_macd = self.macd.line
        previous_signal = self.macd.signal
        was_ready = self._ready()
        self._update_indicators(bar)
        if not trade or not was_ready or not self._ready():
            return None
        return signal_direction(
            previous_macd,
            previous_signal,
            self.macd.line,
            self.macd.signal,
            self.bars_since_oversold,
            self.bars_since_overbought,
            self.config.enable_long,
            self.config.enable_short,
        )

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        self.macd.update_raw(close)
        if not self.rsi.initialized:
            return
        self.bars_since_oversold = bars_since(
            self.bars_since_oversold,
            self.rsi.value <= self.config.rsi_oversold,
        )
        self.bars_since_overbought = bars_since(
            self.bars_since_overbought,
            self.rsi.value >= self.config.rsi_overbought,
        )

    def _ready(self) -> bool:
        return self.rsi.initialized and self.macd.initialized

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, signal_close: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(signal_close)
        if quantity is None:
            return

        if side == OrderSide.BUY:
            stop_loss_pct = self.config.long_stop_loss_pct
            take_profit_pct = self.config.long_take_profit_pct
        else:
            stop_loss_pct = self.config.short_stop_loss_pct
            take_profit_pct = self.config.short_take_profit_pct
        take_profit, stop_loss = protective_prices(
            signal_close,
            side,
            stop_loss_pct,
            take_profit_pct,
        )
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_loss),
        )

    def _ensure_stop(self, close: float, *, is_long: bool) -> bool:
        """Keep a reduce-only stop on the open position; rebuild it after a restart.

        Returns False when the position cannot be protected and must be closed.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        trade_id = self.config.instrument_id
        if self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id):
            return True
        for order in self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id):
            if order.is_reduce_only and order.order_type == OrderType.STOP_MARKET:
                return True
        if is_long:
            pct = float(self.config.long_stop_loss_pct)
            breached = close * 100.0 <= entry * (100.0 - pct)
            _, level = protective_prices(entry, OrderSide.BUY, pct, 0.0)
            exit_side = OrderSide.SELL
        else:
            pct = float(self.config.short_stop_loss_pct)
            breached = close * 100.0 >= entry * (100.0 + pct)
            _, level = protective_prices(entry, OrderSide.SELL, pct, 0.0)
            exit_side = OrderSide.BUY
        if breached:
            return False
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=trade_id,
                order_side=exit_side,
                quantity=positions[0].quantity,
                trigger_price=self.instrument.make_price(level),
                reduce_only=True,
            ),
        )
        return True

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.macd.reset()
        self.bars_since_oversold = None
        self.bars_since_overbought = None
        self._exit_pending = False
        self._deferred_entry = None
