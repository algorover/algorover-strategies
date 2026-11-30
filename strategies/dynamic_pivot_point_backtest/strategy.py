from __future__ import annotations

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


def calculate_pivot_levels(high: float, low: float, close: float) -> tuple[float, float]:
    """Return the R1 and S1 levels derived from one completed daily bar."""
    pivot = (high + low + close) / 3.0
    resistance = pivot + (pivot - low)
    support = pivot - (high - pivot)
    return resistance, support


def update_signal_position(
    close: float,
    resistance: float,
    support: float,
    previous_position: int,
) -> int:
    """Return the persistent FMZ position signal before optional reversal."""
    if close > resistance:
        return 1
    if close < support:
        return -1
    return previous_position


STRATEGY_SLUG = "dynamic-pivot-point-backtest"


def stop_hit(avg_entry_price: float | None, high: float, low: float, stop_loss_pct: float,
             *, is_long: bool) -> bool:
    """Percent stop from the actual average fill, compared scaled by 100; unknown entry fails closed."""
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicPivotPointBacktestConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class DynamicPivotPointBacktest(Strategy):
    """Trade daily breakouts of R1 and S1 calculated from the previous day.

    The raw signal persists while the close remains between the two levels.
    Reversal changes only the traded direction, matching the FMZ Pine source.

    Managed runtime (Strategy Refactor V3): every opening order is sized by the shared
    ``capital_fraction_decision`` with the Runtime exposure snapshot. A direction change
    closes the old position reduce-only first and opens the new side only from
    ``on_position_closed`` once flat with no pending orders. The added ``stop_loss_pct``
    loss exit (not in the source) is checked on completed bars against the actual
    average fill and latches a reduce-only exit until flat with nothing pending.
    """

    def __init__(self, config: DynamicPivotPointBacktestConfig) -> None:
        super().__init__(config)
        if config.bar_type.spec.timedelta != timedelta(days=1):
            raise ValueError("bar_type must use one-day bars")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._previous_ohlc: tuple[float, float, float] | None = None
        self._raw_position = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending_orders():
                self._exit_pending = False
            # Keep the signal state current, but never open on the exit path.
            self._process_bar(bar, trade=False)
            return
        self._process_bar(bar, trade=True)

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_hit(avg, bar.high.as_double(), bar.low.as_double(),
                        float(self.config.stop_loss_pct), is_long=is_long)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self._has_pending_orders():
            return
        self._submit_entry(side, price)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        current = (
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        previous = self._previous_ohlc
        self._previous_ohlc = current
        if previous is None:
            return

        resistance, support = calculate_pivot_levels(*previous)
        self._raw_position = update_signal_position(
            close=current[2],
            resistance=resistance,
            support=support,
            previous_position=self._raw_position,
        )
        target_position = -self._raw_position if self.config.reverse else self._raw_position
        if not trade or target_position == 0 or self._has_pending_orders():
            return
        self._sync_position(target_position, current[2])

    def _sync_position(self, target_position: int, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        side = OrderSide.BUY if target_position > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._previous_ohlc = None
        self._raw_position = 0
