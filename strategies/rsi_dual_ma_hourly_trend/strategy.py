from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-dual-ma-hourly-trend"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


class RsiDualMaHourlyTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_level: PositiveFloat = 50.0
    fast_ma_length: PositiveInt = 10
    slow_ma_length: PositiveInt = 21
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    risk_reward_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class _SimpleMovingAverage:
    """Small deterministic SMA used by the pure signal path and live strategy."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.values: deque[float] = deque()
        self.total = 0.0

    def update(self, value: float) -> float | None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.length:
            self.total -= self.values.popleft()
        if len(self.values) < self.length:
            return None
        return self.total / self.length

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _WilderAverage:
    """Wilder moving average with the same initial SMA seed used by Pine."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class _SignalState:
    """Compute Pine-style RSI, SMA crosses, and ATR from completed bars."""

    def __init__(self, config: RsiDualMaHourlyTrendConfig) -> None:
        self.fast_ma = _SimpleMovingAverage(int(config.fast_ma_length))
        self.slow_ma = _SimpleMovingAverage(int(config.slow_ma_length))
        self.average_gain = _WilderAverage(int(config.rsi_length))
        self.average_loss = _WilderAverage(int(config.rsi_length))
        self.atr = _WilderAverage(int(config.atr_length))
        self.rsi_level = float(config.rsi_level)
        self.previous_close: float | None = None
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool, float] | None:
        fast = self.fast_ma.update(close)
        slow = self.slow_ma.update(close)

        if self.previous_close is None:
            true_range = high - low
            rsi = None
        else:
            change = close - self.previous_close
            average_gain = self.average_gain.update(max(change, 0.0))
            average_loss = self.average_loss.update(max(-change, 0.0))
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
            rsi = self._rsi(average_gain, average_loss)
        atr = self.atr.update(true_range)

        ready = (
            fast is not None
            and slow is not None
            and self.previous_fast is not None
            and self.previous_slow is not None
            and rsi is not None
            and atr is not None
        )
        long_signal = bool(
            ready
            and self.previous_fast <= self.previous_slow
            and fast > slow
            and rsi < self.rsi_level
        )
        short_signal = bool(
            ready
            and self.previous_fast >= self.previous_slow
            and fast < slow
            and rsi > self.rsi_level
        )

        self.previous_close = close
        if fast is not None and slow is not None:
            self.previous_fast = fast
            self.previous_slow = slow
        if not ready:
            return None
        return long_signal, short_signal, atr

    @staticmethod
    def _rsi(average_gain: float | None, average_loss: float | None) -> float | None:
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.fast_ma.reset()
        self.slow_ma.reset()
        self.average_gain.reset()
        self.average_loss.reset()
        self.atr.reset()
        self.previous_close = None
        self.previous_fast = None
        self.previous_slow = None


class RsiDualMaHourlyTrend(Strategy):
    """FMZ 446523 RSI and dual-SMA crossover strategy on hourly bars.

    The source's risk-reward input is retained but intentionally unused because
    the Pine strategy never references it. Its ``profit`` and ``loss`` values
    are tick counts, so ATR is converted through the instrument price increment.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the
    account-balance ``notional_fraction``; reversals close reduce-only first and
    open the bracket only once flat. A position without a working reduce-only
    stop (for example after a restart) is closed through an exit latch because
    the entry-bar ATR distance is not recorded.
    """

    def __init__(self, config: RsiDualMaHourlyTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(config)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        result = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._protection_guard():
            return
        if result is None:
            return
        long_signal, short_signal, atr = result
        if long_signal:
            self._reverse_or_enter(OrderSide.BUY, bar.close.as_double(), atr)
        elif short_signal:
            self._reverse_or_enter(OrderSide.SELL, bar.close.as_double(), atr)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        result = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        return result if trade else None

    def _reverse_or_enter(self, side: OrderSide, close: float, atr: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, atr)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._enter_bracket(side, close, atr)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None or self._exit_pending:
            return
        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending_orders()
        ):
            return
        self._enter_bracket(*deferred)

    def _protection_guard(self) -> bool:
        """Close a position that has no working reduce-only stop; True while the latch runs."""
        if self._exit_pending:
            return self._latch_exit()
        instrument_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(
            instrument_id,
        )
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if not in_position:
            # Flat: reduce-only bracket legs left behind are orphans.
            if open_orders and not inflight and all(o.is_reduce_only for o in open_orders):
                for order in open_orders:
                    self.cancel_order(order)
            return False
        if inflight or any(
            o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders
        ):
            return False
        return self._latch_exit()

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_bracket(self, side: OrderSide, close: float, atr: float) -> None:
        assert self.instrument is not None
        quantity = self._quantity(close)
        if quantity is None:
            return
        tick_size = self.instrument.price_increment.as_double()
        stop_distance = atr * tick_size
        take_profit_distance = float(self.config.atr_multiplier) * atr * tick_size
        if side == OrderSide.BUY:
            stop_price = close - stop_distance
            take_profit_price = close + take_profit_distance
        else:
            stop_price = close + stop_distance
            take_profit_price = close - take_profit_distance
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            sl_order_type=OrderType.STOP_MARKET,
            sl_trigger_price=self.instrument.make_price(stop_price),
            tp_order_type=OrderType.LIMIT,
            tp_price=self.instrument.make_price(take_profit_price),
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
