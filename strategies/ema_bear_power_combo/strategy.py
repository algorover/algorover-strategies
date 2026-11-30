from __future__ import annotations

from datetime import datetime
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def bear_power_value(
    open_price: float,
    high: float,
    low: float,
    close: float,
    previous_close: float | None,
) -> float:
    """Return the source Bear Power value for one completed bar."""
    previous_above_open = previous_close is not None and previous_close > open_price
    if close < open_price:
        return (
            max(close - open_price, high - low)
            if previous_above_open
            else high - low
        )
    if close > open_price:
        return (
            max(previous_close - low, high - close)
            if previous_above_open and previous_close is not None
            else max(open_price - low, high - close)
        )

    upper_range = high - close
    lower_range = close - low
    if upper_range > lower_range:
        return (
            max(previous_close - open_price, high - low)
            if previous_above_open and previous_close is not None
            else high - low
        )
    if upper_range < lower_range:
        return open_price - low
    if previous_close is not None and previous_close < open_price:
        return max(open_price - low, high - close)
    return high - low


def update_bear_power_position(
    previous_position: int,
    value: float,
    sell_level: float,
    buy_level: float,
) -> int:
    """Apply the source thresholds while retaining neutral-range state."""
    if value > sell_level:
        return -1
    if value <= buy_level:
        return 1
    return previous_position


def update_ema_position(
    previous_position: int,
    high: float,
    low: float,
    previous_high: float | None,
    previous_low: float | None,
    previous_close: float | None,
    ema: float,
) -> int:
    """Return the stateful 2/20 EMA position from the Pine source."""
    if previous_high is None or previous_low is None or previous_close is None:
        return previous_position
    highest = max(high, previous_high)
    lowest = min(low, previous_low)
    selected = lowest if lowest > ema or highest < ema else highest
    candidate = 1 if selected < previous_close else previous_position
    return -1 if selected > previous_close else candidate


def combined_signal(ema_position: int, bear_position: int, reverse: bool) -> int:
    """Return long, short, or flat after combining both source states."""
    signal = 1 if ema_position == 1 and bear_position == 1 else 0
    if ema_position == -1 and bear_position == -1:
        signal = -1
    return -signal if reverse else signal


STRATEGY_SLUG = "ema-bear-power-combo"


class EmaBearPowerComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the EMA and Bear Power combination strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    sell_level: float = 10.0
    buy_level: float = 1.0
    reverse: bool = False
    start_time: str = "2005-01-01T00:00:00+00:00"
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000653145
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00078


class EmaBearPowerCombo(Strategy):
    """Preserve the completed-bar signal behavior of FMZ strategy 429466.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the source fixed 1-unit size maps to an
    order_fraction of initial_capital x leverage). A flat signal closes reduce-only;
    an opposite signal closes reduce-only first and opens in ``on_position_closed``
    only when flat with no pending orders. A ``stop_loss_pct`` stop from the actual
    average fill (``avg_px_open``, so it survives restarts) is checked on completed
    bars; a breach cancels open orders and closes reduce-only, latching until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    avg-fill percent stop, exit latch and reduce-only shutdown close.
    """

    def __init__(self, config: EmaBearPowerComboConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.length)
        self.ema_position = 0
        self.bear_position = 0
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.start_time_ns = int(datetime.fromisoformat(config.start_time).timestamp() * 1e9)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_signal(bar)
        if bar.ts_event <= self.start_time_ns:
            signal = 0
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending_orders():
            return

        if signal == 0:
            if in_position:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (signal == 1 and is_long) or (signal == -1 and is_short):
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._submit_entry(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; no strategy memory needed after restart."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        avg = float(positions[0].avg_px_open)
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _update_signal(self, bar: Bar) -> int:
        """Update both persistent indicators and return the combined signal."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.ema.update_raw(close)

        self.ema_position = update_ema_position(
            self.ema_position,
            high,
            low,
            self.previous_high,
            self.previous_low,
            self.previous_close,
            self.ema.value,
        )
        value = bear_power_value(open_price, high, low, close, self.previous_close)
        self.bear_position = update_bear_power_position(
            self.bear_position,
            value,
            self.config.sell_level,
            self.config.buy_level,
        )
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if not self.ema.initialized:
            return 0
        return combined_signal(
            self.ema_position,
            self.bear_position,
            self.config.reverse,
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
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.ema_position = 0
        self.bear_position = 0
        self.previous_high = None
        self.previous_low = None
        self.previous_close = None
        self._exit_pending = False
        self._deferred_entry = None
