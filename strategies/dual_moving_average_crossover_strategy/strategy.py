from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-strategy"


def _stop_breached(
    entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Return True when a completed bar breaches the percent stop from the actual entry.

    Compared scaled by 100 so an exact touch is not missed through float rounding; an
    unknown entry fails closed (exit rather than hold unprotected).
    """
    if entry is None:
        return True
    if is_long:
        return low * 100.0 <= entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= entry * (100.0 + stop_loss_pct)

class _SimpleMovingAverage:
    """Calculate an SMA from the latest fixed-size window of closes."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._values: deque[float] = deque(maxlen=length)
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        if len(self._values) == self._length:
            self._sum -= self._values[0]
        self._values.append(value)
        self._sum += value
        if len(self._values) < self._length:
            return None
        return self._sum / self._length

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


def _crossover_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> int:
    """Return 1 for a bullish cross, -1 for a bearish cross, or 0."""
    if previous_fast <= previous_slow and fast > slow:
        return 1
    if previous_fast >= previous_slow and fast < slow:
        return -1
    return 0


def _long_exit_prices(
    entry_price: float,
    close: float,
    price_increment: float,
    stop_loss_percent: float,
) -> tuple[float, float]:
    """Return long stop and profit prices using the source Pine tick distances."""
    loss_ticks = close * stop_loss_percent / 100.0
    profit_ticks = close * 2.0
    return (
        entry_price - loss_ticks * price_increment,
        entry_price + profit_ticks * price_increment,
    )


class DualMovingAverageCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 10
    slow_ma_length: PositiveInt = 21
    stop_loss_percent: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 25000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0030052
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0037


class DualMovingAverageCrossoverStrategy(Strategy):
    """Trade long-short reversals from two close-price SMA crossovers.

    FMZ strategy 438048 reverses long on a bullish cross and short on a
    bearish cross. Its ``strategy.exit`` applies only to the long entry and
    expresses both exit distances in instrument ticks. The active long exit
    levels are checked against each completed bar before crossover handling.

    Strategy Refactor V3: the source fixed ``trade_size`` is replaced by the shared
    managed capital-fraction decision with the Runtime exposure snapshot. A cross
    closes the opposite position reduce-only first and opens the new side only from
    ``on_position_closed`` once flat with nothing pending. The source long exit is
    kept; V3 adds ``stop_loss_pct`` from the actual average entry price for both
    sides (the source short has no loss exit), checked on completed bars. Every
    exit latches (cancel open orders, keep closing reduce-only) until flat with
    nothing pending.
    """

    def __init__(self, config: DualMovingAverageCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = _SimpleMovingAverage(int(config.fast_ma_length))
        self._slow_ma = _SimpleMovingAverage(int(config.slow_ma_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._long_entry_price: float | None = None
        self._active_long_exit_prices: tuple[float, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        source_exit = is_long and self._long_exit_was_touched(bar)
        stop_exit = in_position and not source_exit and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or source_exit or stop_exit:
            self._long_entry_price = None
            self._active_long_exit_prices = None
            if self._latch_exit(in_position):
                if not source_exit:
                    # The source skips indicator updates only on its own exit bar.
                    self._update_indicators(bar)
                return
            is_long = is_short = False

        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        fast, slow, ready = self._update_indicators(bar)
        if (
            not ready
            or previous_fast is None
            or previous_slow is None
            or self._has_pending()
        ):
            self._refresh_long_exit_prices(bar.close.as_double())
            return

        signal = _crossover_signal(previous_fast, previous_slow, fast, slow)
        if signal == 1:
            self._reverse_to(OrderSide.BUY, bar.close.as_double(), is_long=is_long, is_short=is_short)
        elif signal == -1:
            self._reverse_to(OrderSide.SELL, bar.close.as_double(), is_long=is_long, is_short=is_short)

        self._refresh_long_exit_prices(bar.close.as_double())

    def _update_indicators(self, bar: Bar) -> tuple[float, float, bool]:
        """Update both SMAs and return ``(fast, slow, ready)``."""
        close = bar.close.as_double()
        fast = self._fast_ma.update(close)
        slow = self._slow_ma.update(close)
        if fast is None or slow is None:
            return 0.0, 0.0, False

        self._previous_fast = float(fast)
        self._previous_slow = float(slow)
        return self._previous_fast, self._previous_slow, True

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        return _stop_breached(
            self._entry_reference(), bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct), is_long=is_long,
        )

    def _long_exit_was_touched(self, bar: Bar) -> bool:
        """Return True if the previously active Pine-style long exit was touched."""
        if self._active_long_exit_prices is None or self._has_pending():
            return False

        stop_price, profit_price = self._active_long_exit_prices
        stop_touched = bar.low.as_double() <= stop_price
        profit_touched = bar.high.as_double() >= profit_price
        # A stop-first outcome is deterministic when one OHLC bar touches both.
        return stop_touched or profit_touched

    def _refresh_long_exit_prices(self, close: float) -> None:
        if self.instrument is None or self._long_entry_price is None:
            return
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return

        self._active_long_exit_prices = _long_exit_prices(
            entry_price=self._long_entry_price,
            close=close,
            price_increment=self.instrument.price_increment.as_double(),
            stop_loss_percent=float(self.config.stop_loss_percent),
        )

    def _reverse_to(
        self, side: OrderSide, reference_price: float, *, is_long: bool, is_short: bool,
    ) -> None:
        already_on_side = is_long if side == OrderSide.BUY else is_short
        if already_on_side:
            return

        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, reference_price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, reference_price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._long_entry_price = None
        self._active_long_exit_prices = None
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        quantity = self._quantity(reference_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

        if side == OrderSide.BUY:
            self._long_entry_price = reference_price
            self._active_long_exit_prices = _long_exit_prices(
                entry_price=reference_price,
                close=reference_price,
                price_increment=self.instrument.price_increment.as_double(),
                stop_loss_percent=float(self.config.stop_loss_percent),
            )
        else:
            self._long_entry_price = None
            self._active_long_exit_prices = None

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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_reference(self) -> float | None:
        """Return the actual average entry price of the strategy position, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        return entry if entry > 0.0 else None

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot (never assumes flat)."""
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
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._long_entry_price = None
        self._active_long_exit_prices = None
        self._exit_pending = False
        self._deferred_entry = None
