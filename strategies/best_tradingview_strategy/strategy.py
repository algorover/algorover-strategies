from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BestTradingViewStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults of FMZ strategy 362059."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 15
    bb_stddev: PositiveFloat = 2.0
    fast_sma_length: PositiveInt = 14
    slow_sma_length: PositiveInt = 42
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    rsi_ma_length: PositiveInt = 14
    rsi_bb_stddev: PositiveFloat = 2.0
    ema_length: PositiveInt = 200
    trail_activation_ticks: PositiveInt = 100
    trail_offset_ticks: PositiveInt = 50
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class BestTradingViewStrategy(Strategy):
    """Trade lower-band crossings and arm the source trailing exits."""

    def __init__(self, config: BestTradingViewStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_stddev)
        self._closes: deque[float] = deque(maxlen=config.slow_sma_length)
        self._previous_close: float | None = None
        self._previous_lower: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_reference: float | None = None
        self._trail_armed = False
        self._trail_extreme: float | None = None
        self._pending_reversal: OrderSide | None = None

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
            close, fast, slow = self._record_bar(data)
            if fast is not None and slow is not None and self.bollinger.initialized:
                self._store_previous(close, fast, slow)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close, fast, slow = self._record_bar(bar)
        if fast is None or slow is None or not self.bollinger.initialized:
            return
        if self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._pending_reversal is not None:
            if self.portfolio.is_flat(self.config.instrument_id):
                side = self._pending_reversal
                self._pending_reversal = None
                self._submit_entry(side, close)
            self._store_previous(close, fast, slow)
            return

        if (is_long or is_short) and self._trail_armed:
            tick_size = self.instrument.price_increment.as_double()
            exited, self._trail_extreme = self._advance_trailing_exit(
                is_long=is_long,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                entry_reference=self._entry_reference,
                activation_distance=self.config.trail_activation_ticks * tick_size,
                offset_distance=self.config.trail_offset_ticks * tick_size,
                extreme=self._trail_extreme,
            )
            if exited:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_position_state()
                self._store_previous(close, fast, slow)
                return

        entry_side = self._entry_side(
            close=close,
            lower=self.bollinger.lower,
            previous_close=self._previous_close,
            previous_lower=self._previous_lower,
            fast=fast,
            slow=slow,
        )
        if entry_side is not None:
            reversing = (entry_side == OrderSide.BUY and is_short) or (
                entry_side == OrderSide.SELL and is_long
            )
            if not is_long and not is_short or reversing:
                self._enter(entry_side, close)
                self._store_previous(close, fast, slow)
                return

        if is_long and self._crossed_above(slow, fast, self._previous_slow, self._previous_fast):
            self._trail_armed = True
        elif is_short and self._crossed_above(fast, slow, self._previous_fast, self._previous_slow):
            self._trail_armed = True

        self._store_previous(close, fast, slow)

    def _record_bar(self, bar: Bar) -> tuple[float, float | None, float | None]:
        """Update bar state and return close, fast SMA, and slow SMA."""
        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        self._closes.append(close)
        fast = self._sma(self._closes, self.config.fast_sma_length)
        slow = self._sma(self._closes, self.config.slow_sma_length)
        return close, fast, slow

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    @staticmethod
    def _sma(values: deque[float], length: int) -> float | None:
        """Return the trailing arithmetic mean or None before warm-up."""
        if len(values) < length:
            return None
        trailing = list(values)[-length:]
        return sum(trailing) / length

    @staticmethod
    def _entry_side(
        *,
        close: float,
        lower: float,
        previous_close: float | None,
        previous_lower: float | None,
        fast: float,
        slow: float,
    ) -> OrderSide | None:
        """Return the FMZ entry direction after an exact lower-band crossing."""
        if previous_close is None or previous_lower is None:
            return None
        if fast > slow and previous_close <= previous_lower and close > lower:
            return OrderSide.BUY
        if fast < slow and previous_close >= previous_lower and close < lower:
            return OrderSide.SELL
        return None

    @staticmethod
    def _crossed_above(
        current_a: float,
        current_b: float,
        previous_a: float | None,
        previous_b: float | None,
    ) -> bool:
        """Return Pine-compatible crossover semantics for two numeric series."""
        return (
            previous_a is not None
            and previous_b is not None
            and current_a > current_b
            and previous_a <= previous_b
        )

    @staticmethod
    def _advance_trailing_exit(
        *,
        is_long: bool,
        high: float,
        low: float,
        entry_reference: float | None,
        activation_distance: float,
        offset_distance: float,
        extreme: float | None,
    ) -> tuple[bool, float | None]:
        """Return (exit_triggered, updated_extreme) for the active bar."""
        if entry_reference is None:
            return False, extreme
        if is_long:
            activation = entry_reference + activation_distance
            if extreme is None and high < activation:
                return False, None
            updated = max(high, activation if extreme is None else extreme)
            return low <= updated - offset_distance, updated

        activation = entry_reference - activation_distance
        if extreme is None and low > activation:
            return False, None
        updated = min(low, activation if extreme is None else extreme)
        return high >= updated + offset_distance, updated

    def _enter(self, side: OrderSide, signal_close: float) -> None:
        """Submit a managed entry or close first before a deferred reversal."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            self._pending_reversal = side
            self._clear_position_state()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, signal_close)

    def _submit_entry(self, side: OrderSide, signal_close: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(signal_close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_reference = signal_close
        self._trail_armed = False
        self._trail_extreme = None

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="best-tradingview-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="best-tradingview-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def _store_previous(self, close: float, fast: float, slow: float) -> None:
        self._previous_close = close
        self._previous_lower = self.bollinger.lower
        self._previous_fast = fast
        self._previous_slow = slow

    def _clear_position_state(self) -> None:
        self._entry_reference = None
        self._trail_armed = False
        self._trail_extreme = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._closes.clear()
        self._previous_close = None
        self._previous_lower = None
        self._previous_fast = None
        self._previous_slow = None
        self._clear_position_state()
        self._pending_reversal = None
