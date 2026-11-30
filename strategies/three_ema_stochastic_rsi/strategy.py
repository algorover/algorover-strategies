from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "three-ema-stochastic-rsi"


class ThreeEmaStochasticRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 8
    ema_middle_period: PositiveInt = 14
    ema_slow_period: PositiveInt = 50
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_period: PositiveInt = 14
    stoch_period: PositiveInt = 14
    atr_period: PositiveInt = 14
    take_profit_multiplier: PositiveFloat = 2.0
    stop_loss_multiplier: PositiveFloat = 3.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ThreeEmaStochasticRsi(Strategy):
    """Long-only three-EMA trend strategy with Stochastic RSI confirmation.

    A bullish K/D cross opens one long position while the three EMAs are
    strictly ordered. The ATR value from the bar before the signal is frozen
    until the market entry fills, then fixed stop-loss and take-profit orders
    are submitted from the actual average entry price.
    """

    def __init__(self, config: ThreeEmaStochasticRsiConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_multiplier < 0.01 or config.take_profit_multiplier < 0.01:
            raise ValueError("ATR exit multipliers must be >= 0.01")
        self.instrument: Instrument | None = None
        self._ema_fast: float | None = None
        self._ema_middle: float | None = None
        self._ema_slow: float | None = None
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        history_size = config.stoch_period + config.smooth_k + config.smooth_d + 2
        self._rsi_values: deque[float] = deque(maxlen=history_size)
        self._raw_stoch_values: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d + 1)
        self._atr: float | None = None
        self._true_ranges: list[float] = []
        self._entry_atr: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_k = self._k_values[-1] if self._k_values else None
        previous_d = self._current_d()
        previous_atr = self._atr
        self._update_indicators(high, low, close)
        current_k = self._k_values[-1] if self._k_values else None
        current_d = self._current_d()

        if not trade:
            return
        in_position = bool(
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )
        if self._exit_pending and self._latch_exit(in_position):
            return
        if in_position and not self._has_stop_order():
            # Position without a working protective stop (e.g. after restart): close it.
            self._latch_exit(True)
            return
        if previous_atr is None or self._has_exposure_or_orders():
            return
        if self._long_signal(previous_k, previous_d, current_k, current_d):
            quantity = self._quantity(close)
            if quantity is None:
                return
            self._entry_atr = previous_atr
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                )
            )

    def _update_indicators(self, high: float, low: float, close: float) -> None:
        self._ema_fast = self._next_ema(self._ema_fast, close, self.config.ema_fast_period)
        self._ema_middle = self._next_ema(self._ema_middle, close, self.config.ema_middle_period)
        self._ema_slow = self._next_ema(self._ema_slow, close, self.config.ema_slow_period)

        prior_close = self._previous_close
        true_range = high - low
        if prior_close is not None:
            true_range = max(true_range, abs(high - prior_close), abs(low - prior_close))
        self._update_atr(true_range)

        if prior_close is None:
            self._previous_close = close
            return
        change = close - prior_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.config.rsi_period:
                return
            self._average_gain = sum(self._seed_gains) / self.config.rsi_period
            self._average_loss = sum(self._seed_losses) / self.config.rsi_period
        else:
            period = self.config.rsi_period
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period

        if self._average_loss == 0.0:
            rsi = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            ratio = self._average_gain / self._average_loss
            rsi = 100.0 - 100.0 / (1.0 + ratio)
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.config.stoch_period:
            return
        window = list(self._rsi_values)[-self.config.stoch_period :]
        lowest, highest = min(window), max(window)
        raw = 0.0 if highest == lowest else 100.0 * (window[-1] - lowest) / (highest - lowest)
        self._raw_stoch_values.append(raw)
        if len(self._raw_stoch_values) == self.config.smooth_k:
            self._k_values.append(sum(self._raw_stoch_values) / self.config.smooth_k)

    @staticmethod
    def _next_ema(previous: float | None, value: float, period: int) -> float:
        """Return the next Pine-compatible EMA value seeded by the first close."""
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    def _update_atr(self, true_range: float) -> None:
        """Update Wilder ATR, matching Pine ATR and its initial SMA seed."""
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.config.atr_period:
                self._atr = sum(self._true_ranges) / self.config.atr_period
            return
        period = self.config.atr_period
        self._atr = (self._atr * (period - 1) + true_range) / period

    def _current_d(self) -> float | None:
        if len(self._k_values) < self.config.smooth_d:
            return None
        values = list(self._k_values)[-self.config.smooth_d :]
        return sum(values) / self.config.smooth_d

    def _long_signal(
        self,
        previous_k: float | None,
        previous_d: float | None,
        current_k: float | None,
        current_d: float | None,
    ) -> bool:
        """Return whether the source long condition is true on the current bar."""
        values = (
            self._ema_fast,
            self._ema_middle,
            self._ema_slow,
            previous_k,
            previous_d,
            current_k,
            current_d,
        )
        if any(value is None for value in values):
            return False
        assert self._ema_fast is not None
        assert self._ema_middle is not None
        assert self._ema_slow is not None
        assert previous_k is not None
        assert previous_d is not None
        assert current_k is not None
        assert current_d is not None
        return (
            self._ema_fast > self._ema_middle > self._ema_slow
            and previous_k <= previous_d
            and current_k > current_d
        )

    def _has_exposure_or_orders(self) -> bool:
        return bool(
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_stop_order(self) -> bool:
        orders = list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
        orders += list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
        return any(order.order_type == OrderType.STOP_MARKET and order.is_reduce_only for order in orders)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._entry_atr = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    @staticmethod
    def _exit_levels(
        entry_price: float,
        atr: float,
        take_profit_multiplier: float,
        stop_loss_multiplier: float,
    ) -> tuple[float, float]:
        """Return the fixed ``(stop_loss, take_profit)`` price pair."""
        return (
            entry_price - atr * stop_loss_multiplier,
            entry_price + atr * take_profit_multiplier,
        )

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id != self.config.instrument_id or self._entry_atr is None or self._exit_pending:
            return
        assert self.instrument is not None
        stop_loss, take_profit = self._exit_levels(
            event.avg_px_open,
            self._entry_atr,
            self.config.take_profit_multiplier,
            self.config.stop_loss_multiplier,
        )
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=event.quantity,
            trigger_price=self.instrument.make_price(stop_loss),
            reduce_only=True,
        )
        take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=event.quantity,
            price=self.instrument.make_price(take_profit),
            reduce_only=True,
        )
        self.submit_order(stop_order, position_id=event.position_id)
        self.submit_order(take_profit_order, position_id=event.position_id)

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)
            self._entry_atr = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ema_fast = None
        self._ema_middle = None
        self._ema_slow = None
        self._previous_close = None
        self._average_gain = None
        self._average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi_values.clear()
        self._raw_stoch_values.clear()
        self._k_values.clear()
        self._atr = None
        self._true_ranges.clear()
        self._entry_atr = None
