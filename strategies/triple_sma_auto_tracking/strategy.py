from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-sma-auto-tracking"


class TripleSmaAutoTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 200
    medium_period: PositiveInt = 400
    slow_period: PositiveInt = 600
    oscillator_period: PositiveInt = 50
    oscillator_smoothing: PositiveInt = 5
    upper_level: PositiveFloat = 95.0
    lower_level: PositiveFloat = 5.0
    max_intraday_filled_orders: PositiveInt = 2500
    take_profit_1_pct: PositiveFloat = 1.0
    take_profit_2_pct: PositiveFloat = 2.0
    take_profit_3_pct: PositiveFloat = 6.0
    take_profit_1_quantity_pct: PositiveFloat = 30.0
    take_profit_2_quantity_pct: PositiveFloat = 30.0
    take_profit_3_quantity_pct: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 26
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7673


class _SmoothedMovingAverage:
    """Pine-compatible SMMA seeded with an SMA of the requested period."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class TripleSmaAutoTracking(Strategy):
    """Triple-SMMA trend strategy with StochClose reversal entries.

    The source risk-limit call is commented out, so the retained
    ``max_intraday_filled_orders`` input intentionally has no runtime effect.
    Pine's default pyramiding setting permits one position per direction.

    Managed runtime (Strategy Refactor V3): every opening is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy fixed 1 BTC) against the
    Runtime exposure snapshot. An opposite signal cancels the take-profit orders and closes
    the old side reduce-only first; the new side opens only from ``on_position_closed`` once
    flat with no pending orders. The resting take-profit limits are reduce-only. A
    ``stop_loss_pct`` loss exit from the actual average fill and the source three-SMMA trend
    stop close through a persistent exit latch (cancel orders, reduce-only close until flat
    with nothing pending); a position without an average price is latch-closed.
    """

    def __init__(self, config: TripleSmaAutoTrackingConfig) -> None:
        super().__init__(config)
        self._validate_config(config)
        self.instrument: Instrument | None = None
        self._fast = _SmoothedMovingAverage(config.fast_period)
        self._medium = _SmoothedMovingAverage(config.medium_period)
        self._slow = _SmoothedMovingAverage(config.slow_period)
        self._close_window: deque[float] = deque(maxlen=config.oscillator_period)
        self._raw_stoch: deque[float | None] = deque(maxlen=config.oscillator_smoothing)
        self._previous_stoch: float | None = None
        self._tp_side: int = 0
        self._exit_pending = False
        self._deferred_entry: int | None = None
        self._last_close = 0.0

    @staticmethod
    def _validate_config(config: TripleSmaAutoTrackingConfig) -> None:
        if not config.fast_period < config.medium_period < config.slow_period:
            raise ValueError("SMMA periods must be strictly increasing")
        if config.lower_level >= config.upper_level:
            raise ValueError("lower_level must be less than upper_level")
        quantities = (
            config.take_profit_1_quantity_pct,
            config.take_profit_2_quantity_pct,
            config.take_profit_3_quantity_pct,
        )
        if any(value > 100.0 for value in quantities) or sum(quantities) > 100.0:
            raise ValueError("Take-profit quantities must total no more than 100 percent")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")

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
        close = bar.close.as_double()
        previous_stoch = self._previous_stoch
        fast, medium, slow, current_stoch = self._update_indicators(close)
        if not trade:
            return
        self._deferred_entry = None
        self._last_close = close
        if self._exit_pending and self._latch_exit():
            return
        if self._stop_hit(bar):
            self._latch_exit()
            return
        if None in (fast, medium, slow, previous_stoch, current_stoch):
            return

        direction = self._signal_direction(
            close=close,
            slow=float(slow),
            previous_stoch=float(previous_stoch),
            current_stoch=float(current_stoch),
            lower_level=self.config.lower_level,
            upper_level=self.config.upper_level,
        )
        stop_direction = self._stop_direction(
            close=close,
            fast=float(fast),
            medium=float(medium),
            slow=float(slow),
        )

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long and stop_direction < 0) or (is_short and stop_direction > 0):
            self._latch_exit()
            return
        if direction != 0 and not self._has_inflight_orders():
            self._apply_signal(direction)

    def _update_indicators(
        self,
        close: float,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        fast = self._fast.update(close)
        medium = self._medium.update(close)
        slow = self._slow.update(close)
        self._close_window.append(close)

        current_stoch: float | None = None
        if len(self._close_window) == self.config.oscillator_period:
            lowest = min(self._close_window)
            highest = max(self._close_window)
            raw = None if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._raw_stoch.append(raw)
            if len(self._raw_stoch) == self.config.oscillator_smoothing and all(
                value is not None for value in self._raw_stoch
            ):
                current_stoch = sum(float(value) for value in self._raw_stoch) / len(self._raw_stoch)
        self._previous_stoch = current_stoch
        return fast, medium, slow, current_stoch

    @staticmethod
    def _signal_direction(
        *,
        close: float,
        slow: float,
        previous_stoch: float,
        current_stoch: float,
        lower_level: float,
        upper_level: float,
    ) -> int:
        """Return 1 for long, -1 for short, or 0 for no entry."""
        if close > slow and previous_stoch >= lower_level and current_stoch < lower_level:
            return 1
        if close < slow and previous_stoch <= upper_level and current_stoch > upper_level:
            return -1
        return 0

    @staticmethod
    def _stop_direction(*, close: float, fast: float, medium: float, slow: float) -> int:
        """Return the trend side after a close clears all three SMMAs."""
        if close > fast and close > medium and close > slow:
            return 1
        if close < fast and close < medium and close < slow:
            return -1
        return 0

    def _has_inflight_orders(self) -> bool:
        # Resting take-profit orders must not suppress a later reversal signal.
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _apply_signal(self, direction: int) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction > 0 and is_long) or (direction < 0 and is_short):
            return
        if is_long or is_short:
            # Close the old side first; the new side opens only once actually flat.
            self._deferred_entry = direction
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._tp_side = 0
            return
        self._enter(direction)

    def _enter(self, direction: int) -> None:
        quantity = self._qty(self._last_close)
        if quantity is None:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_position_opened(self, event) -> None:
        """Place the three source percentage exits immediately after entry fill."""
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        direction = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
        if direction == self._tp_side:
            return
        self._tp_side = direction
        entry_price = float(position.avg_px_open)
        initial_quantity = position.quantity.as_double()
        levels = (
            self.config.take_profit_1_pct,
            self.config.take_profit_2_pct,
            self.config.take_profit_3_pct,
        )
        quantity_pcts = (
            self.config.take_profit_1_quantity_pct,
            self.config.take_profit_2_quantity_pct,
            self.config.take_profit_3_quantity_pct,
        )
        exit_side = OrderSide.SELL if direction > 0 else OrderSide.BUY
        for level, quantity_pct in zip(levels, quantity_pcts):
            raw_quantity = initial_quantity * quantity_pct / 100.0
            try:
                quantity = self.instrument.make_qty(raw_quantity, round_down=True)
            except ValueError:
                continue
            if quantity.as_double() <= 0.0:
                continue
            multiplier = 1.0 + direction * level / 100.0
            price = self.instrument.make_price(entry_price * multiplier)
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=self.config.instrument_id,
                    order_side=exit_side,
                    quantity=quantity,
                    price=price,
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                )
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
    def _stop_hit(self, bar: Bar) -> bool:
        """Return True when the completed bar breached the stop from the actual average."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        average = float(positions[0].avg_px_open) if positions else 0.0
        if average <= 0.0:
            return True  # untracked position: fail closed
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._tp_side = 0
        self.cancel_all_orders(self.config.instrument_id)
        if not self._is_flat():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._tp_side = 0
        direction = self._deferred_entry
        if direction is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending_orders():
            return
        self._deferred_entry = None
        self._enter(direction)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._medium.reset()
        self._slow.reset()
        self._close_window.clear()
        self._raw_stoch.clear()
        self._previous_stoch = None
        self._tp_side = 0
        self._exit_pending = False
        self._deferred_entry = None
        self._last_close = 0.0
