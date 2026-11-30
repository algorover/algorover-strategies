from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-indicator-oscillation"

def select_entry_signal(
    rsi: float,
    k_value: float,
    oversold: float,
    overbought: float,
) -> int:
    """Return the source entry direction for one completed bar."""
    if rsi < oversold and k_value < oversold:
        return 1
    if rsi > overbought and k_value > overbought:
        return -1
    return 0


def exit_was_touched(
    position: int,
    high: float,
    low: float,
    reference_close: float,
    stop_loss: float,
    take_profit: float,
) -> bool:
    """Return whether the prior close-relative Pine exit was touched."""
    if position > 0:
        return low <= reference_close - stop_loss or high >= reference_close + take_profit
    if position < 0:
        return high >= reference_close + stop_loss or low <= reference_close - take_profit
    return False


class _DualIndicatorCalculator:
    """Calculate Pine-style stochastic K, D, and Wilder RSI from bars."""

    def __init__(self, fast_k: int, slow_k: int, slow_d: int, rsi_period: int) -> None:
        self.fast_k = fast_k
        self.slow_k = slow_k
        self.slow_d = slow_d
        self.rsi_period = rsi_period
        self.highs: deque[float] = deque(maxlen=fast_k)
        self.lows: deque[float] = deque(maxlen=fast_k)
        self.raw_k_values: deque[float] = deque(maxlen=slow_k)
        self.k_values: deque[float] = deque(maxlen=slow_d)
        self.previous_close: float | None = None
        self.seed_gains: deque[float] = deque(maxlen=rsi_period)
        self.seed_losses: deque[float] = deque(maxlen=rsi_period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, float | None, float | None]:
        """Update one bar and return `(k, d, rsi)` after each stage is ready."""
        self.highs.append(high)
        self.lows.append(low)

        k_value: float | None = None
        d_value: float | None = None
        if len(self.highs) == self.fast_k:
            lowest = min(self.lows)
            highest = max(self.highs)
            raw_k = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self.raw_k_values.append(raw_k)
            if len(self.raw_k_values) == self.slow_k:
                k_value = sum(self.raw_k_values) / self.slow_k
                self.k_values.append(k_value)
                if len(self.k_values) == self.slow_d:
                    d_value = sum(self.k_values) / self.slow_d

        rsi_value = self._update_rsi(close)
        return k_value, d_value, rsi_value

    def _update_rsi(self, close: float) -> float | None:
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
            if len(self.seed_gains) < self.rsi_period:
                return None
            self.average_gain = sum(self.seed_gains) / self.rsi_period
            self.average_loss = sum(self.seed_losses) / self.rsi_period
        else:
            weight = self.rsi_period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.rsi_period
            self.average_loss = (self.average_loss * weight + loss) / self.rsi_period

        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        """Clear all rolling indicator state."""
        self.highs.clear()
        self.lows.clear()
        self.raw_k_values.clear()
        self.k_values.clear()
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None


class DualIndicatorOscillationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ input defaults.

    The legacy fixed ``trade_size`` is replaced by managed capital-fraction sizing:
    ``initial_capital * leverage * order_fraction`` is the target opening notional,
    capped by Runtime current equity, gross position and reserved opening orders.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    fast_k: PositiveInt = 14
    slow_k: PositiveInt = 3
    slow_d: PositiveInt = 3
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    rsi_period: PositiveInt = 14
    stop_loss: PositiveFloat = 100.0
    take_profit: PositiveFloat = 100.0
    risk_stop_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DualIndicatorOscillation(Strategy):
    """Trade stochastic and RSI extremes from FMZ strategy 432797.

    The source close-relative exit is kept; V3 adds an always-on ``risk_stop_pct``
    loss exit from the actual average fill, checked on completed bars through the
    persistent exit latch.
    """

    def __init__(self, config: DualIndicatorOscillationConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("Oversold must be below overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.risk_stop_pct < 100.0:
            raise ValueError("risk_stop_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.indicator = _DualIndicatorCalculator(
            config.fast_k,
            config.slow_k,
            config.slow_d,
            config.rsi_period,
        )
        self.reference_close: float | None = None
        self._exit_pending = False
        self._pending_entry: OrderSide | None = None
        self._last_close: float | None = None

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
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        position = 1 if is_long else -1 if is_short else 0
        touched = self.reference_close is not None and exit_was_touched(
            position,
            high,
            low,
            self.reference_close,
            self.config.stop_loss,
            self.config.take_profit,
        )

        risk_stop = position != 0 and self._risk_stop_breached(position, high, low)

        k_value, _, rsi_value = self._update_indicator(bar)
        self.reference_close = close
        self._last_close = close
        if self._exit_pending or touched or risk_stop:
            # Persistent exit latch: cancel orders and keep closing until flat.
            if self._latch_exit(position != 0):
                return
            is_long = is_short = False
        # A deferred reversal belongs only to the bar that produced it.
        self._pending_entry = None
        if self._has_pending_orders():
            return
        if k_value is None or rsi_value is None:
            return

        signal = select_entry_signal(
            rsi_value,
            k_value,
            self.config.oversold,
            self.config.overbought,
        )
        if signal == 0 or (signal == 1 and is_long) or (signal == -1 and is_short):
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        if is_long or is_short:
            # Close-then-open reversal: open only once the account is actually flat.
            self._pending_entry = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and reduce-only close; return True while the exit is in progress."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _risk_stop_breached(self, position: int, high: float, low: float) -> bool:
        """Always-on loss exit measured from the actual average fill on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        pct = float(self.config.risk_stop_pct)
        if position > 0:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only when flat with no pending orders."""
        side = self._pending_entry
        if side is None or self._exit_pending or self._last_close is None:
            return
        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending_orders()
        ):
            return
        self._pending_entry = None
        self._submit_entry(side, self._last_close)

    def _update_indicator(
        self,
        bar: Bar,
    ) -> tuple[float | None, float | None, float | None]:
        return self.indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed market entry from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self.reference_close = None
        self._exit_pending = False
        self._pending_entry = None
        self._last_close = None
