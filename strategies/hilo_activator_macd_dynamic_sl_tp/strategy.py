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

STRATEGY_SLUG = "hilo-activator-macd-dynamic-sl-tp"


def signal_direction(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    hilo_activator: float | None,
    close: float,
) -> OrderSide | None:
    """Return the PineScript direction for a completed bar."""
    is_uptrend = hilo_activator is None or hilo_activator <= close
    is_downtrend = hilo_activator is not None and hilo_activator > close
    if previous_macd <= previous_signal and macd > signal and is_uptrend:
        return OrderSide.BUY
    if previous_macd >= previous_signal and macd < signal and is_downtrend:
        return OrderSide.SELL
    return None


def protective_prices(
    close: float,
    atr: float,
    side: OrderSide,
    stop_loss_atr: float,
    take_profit_atr: float,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices from the signal close."""
    if side == OrderSide.BUY:
        return close + take_profit_atr * atr, close - stop_loss_atr * atr
    return close - take_profit_atr * atr, close + stop_loss_atr * atr


class _Macd:
    """Calculate the MACD line and signal with repository-verified EMA calls."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal_average = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self.fast.initialized
            and self.slow.initialized
            and self.signal_average.initialized
        )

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


class _WilderAtr:
    """Calculate PineScript true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self.initialized = False

    def update_raw(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if not self.initialized:
            self.seed.append(true_range)
            if len(self.seed) < self.period:
                return
            self.value = sum(self.seed) / self.period
            self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + true_range) / self.period

    def reset(self) -> None:
        self.previous_close = None
        self.seed.clear()
        self.value = 0.0
        self.initialized = False


class _HiloActivator:
    """Replicate the three ordered valuewhen expressions from the source."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.highs: deque[float] = deque(maxlen=period)
        self.lows: deque[float] = deque(maxlen=period)
        self.closes: deque[float] = deque(maxlen=2)
        self.rolling_highs: deque[float] = deque(maxlen=2)
        self.rolling_lows: deque[float] = deque(maxlen=2)
        occurrence_count = period + 1
        self.high_break_values: deque[float] = deque(maxlen=occurrence_count)
        self.low_break_values: deque[float] = deque(maxlen=occurrence_count)
        self.reversal_values: deque[float] = deque(maxlen=occurrence_count)
        self.value: float | None = None

    def update_raw(self, high: float, low: float, close: float) -> None:
        previous_close = self.closes[-1] if self.closes else None
        previous_high = self.rolling_highs[-1] if self.rolling_highs else None
        previous_low = self.rolling_lows[-1] if self.rolling_lows else None
        two_bars_ago_high = self.rolling_highs[-2] if len(self.rolling_highs) == 2 else None
        two_bars_ago_low = self.rolling_lows[-2] if len(self.rolling_lows) == 2 else None

        self.highs.append(high)
        self.lows.append(low)
        rolling_high = max(self.highs)
        rolling_low = min(self.lows)

        if (
            previous_close is not None
            and previous_high is not None
            and two_bars_ago_high is not None
            and close > previous_high
            and previous_close < two_bars_ago_high
        ):
            self.high_break_values.append(rolling_high)
        if (
            previous_close is not None
            and previous_low is not None
            and two_bars_ago_low is not None
            and close < previous_low
            and previous_close > two_bars_ago_low
        ):
            self.low_break_values.append(rolling_low)
        if (
            previous_close is not None
            and previous_high is not None
            and previous_low is not None
            and previous_close > previous_high
            and close < previous_low
        ):
            self.reversal_values.append(rolling_low)

        self.value = self._occurrence(self.high_break_values)
        if self.value is None:
            self.value = self._occurrence(self.low_break_values)
        if self.value is None:
            self.value = self._occurrence(self.reversal_values)

        self.closes.append(close)
        self.rolling_highs.append(rolling_high)
        self.rolling_lows.append(rolling_low)

    def _occurrence(self, values: deque[float]) -> float | None:
        """Return occurrence=period, where zero denotes the latest match."""
        if len(values) < self.period + 1:
            return None
        return values[0]

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.rolling_highs.clear()
        self.rolling_lows.clear()
        self.high_break_values.clear()
        self.low_break_values.clear()
        self.reversal_values.clear()
        self.value = None


class HiloActivatorMacdDynamicSlTpStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the hourly Hilo Activator and MACD strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    hilo_period: PositiveInt = 4
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_smoothing: PositiveInt = 9
    atr_period: PositiveInt = 14
    stop_loss_atr: PositiveFloat = 1.0
    take_profit_atr: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class HiloActivatorMacdDynamicSlTpStrategy(Strategy):
    """Faithful bar-based migration of FMZ strategy 454729.

    Managed runtime contract: every bracket entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot;
    ``order_fraction`` replaces the legacy fixed 1 SOL quantity. The ATR stop-loss
    and take-profit stay resting bracket children. A position with no working stop
    order (e.g. after a restart or a partially failed reversal close) cannot be
    protected, so open orders are cancelled and it is closed reduce-only through a
    persistent latch until actually flat with nothing pending; no entry is taken on
    that path. An opposite signal only cancels and closes reduce-only; a new entry
    needs a later signal while flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (fixed 1 SOL → order
    fraction), unprotected-position exit latch.
    """

    def __init__(self, config: HiloActivatorMacdDynamicSlTpStrategyConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than MACD slow length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_atr < 0.1:
            raise ValueError("stop_loss_atr must be >= 0.1")
        self.instrument: Instrument | None = None
        self.hilo = _HiloActivator(config.hilo_period)
        self.macd = _Macd(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_smoothing,
        )
        self.atr = _WilderAtr(config.atr_period)
        self._exit_pending = False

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
        previous_macd = self.macd.line
        previous_signal = self.macd.signal
        self._update_indicators(bar)
        in_position = self._has_position()
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position and not self._has_protective_stop():
            self._latch_exit(True)
            return
        if not self.macd.initialized or not self.atr.initialized:
            return
        side = signal_direction(
            previous_macd,
            previous_signal,
            self.macd.line,
            self.macd.signal,
            self.hilo.value,
            bar.close.as_double(),
        )
        if side is None:
            return
        if self._position_is_opposite(side):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not self._has_position() and not self._has_pending_orders():
            self._submit_entry(side, bar.close.as_double())

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.hilo.update_raw(high, low, close)
        self.macd.update_raw(close)
        self.atr.update_raw(high, low, close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_position(self) -> bool:
        return self.portfolio.is_net_long(
            self.config.instrument_id
        ) or self.portfolio.is_net_short(self.config.instrument_id)

    def _position_is_opposite(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_short(self.config.instrument_id)
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _has_protective_stop(self) -> bool:
        orders = list(self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )) + list(self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))
        return any(order.order_type in (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)
                   for order in orders)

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

    def _submit_entry(self, side: OrderSide, signal_close: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(signal_close)
        if quantity is None:
            return
        take_profit, stop_loss = protective_prices(
            signal_close,
            self.atr.value,
            side,
            self.config.stop_loss_atr,
            self.config.take_profit_atr,
        )
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_loss),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.hilo.reset()
        self.macd.reset()
        self.atr.reset()
        self._exit_pending = False
