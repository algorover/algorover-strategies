from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-crossover-trend-tracking-strategy"


def source_value(bar: Bar, source: str) -> float:
    """Return the PineScript price source selected for an input bar."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    values = {
        "OPEN": open_price,
        "HIGH": high,
        "LOW": low,
        "CLOSE": close,
        "HL2": (high + low) / 2.0,
        "HLC3": (high + low + close) / 3.0,
        "HLCC4": (high + low + close + close) / 4.0,
        "OHLC4": (open_price + high + low + close) / 4.0,
    }
    try:
        return values[source]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {source}") from exc


def crossover_action(
    previous_fast_above: bool | None,
    fast: float,
    slow: float,
    invert: bool,
) -> tuple[str | None, bool]:
    """Return the crossover action and current effective direction state."""
    fast_above = fast >= slow
    direction = not fast_above if invert else fast_above
    if previous_fast_above is None:
        return None, direction
    if not previous_fast_above and direction:
        return "LONG", direction
    if previous_fast_above and not direction:
        return "SHORT", direction
    return None, direction


def risk_exit_state(
    *,
    side: str,
    entry_price: float,
    high: float,
    low: float,
    tick_size: float,
    take_profit_ticks: int,
    stop_loss_ticks: int,
    trailing_stop_ticks: int,
    trailing_offset_ticks: int,
    trailing_extreme: float | None,
) -> tuple[bool, float | None]:
    """Return whether risk controls exit and the updated trailing extreme."""
    if side == "LONG":
        if stop_loss_ticks >= 1 and low <= entry_price - stop_loss_ticks * tick_size:
            return True, trailing_extreme
        if take_profit_ticks >= 1 and high >= entry_price + take_profit_ticks * tick_size:
            return True, trailing_extreme
        if trailing_stop_ticks >= 1 and trailing_offset_ticks >= 1:
            activation = entry_price + trailing_stop_ticks * tick_size
            if trailing_extreme is None and high >= activation:
                trailing_extreme = high
            elif trailing_extreme is not None:
                trailing_extreme = max(trailing_extreme, high)
            if trailing_extreme is not None:
                stop = trailing_extreme - trailing_offset_ticks * tick_size
                if low <= stop:
                    return True, trailing_extreme
        return False, trailing_extreme
    if side == "SHORT":
        if stop_loss_ticks >= 1 and high >= entry_price + stop_loss_ticks * tick_size:
            return True, trailing_extreme
        if take_profit_ticks >= 1 and low <= entry_price - take_profit_ticks * tick_size:
            return True, trailing_extreme
        if trailing_stop_ticks >= 1 and trailing_offset_ticks >= 1:
            activation = entry_price - trailing_stop_ticks * tick_size
            if trailing_extreme is None and low <= activation:
                trailing_extreme = low
            elif trailing_extreme is not None:
                trailing_extreme = min(trailing_extreme, low)
            if trailing_extreme is not None:
                stop = trailing_extreme + trailing_offset_ticks * tick_size
                if high >= stop:
                    return True, trailing_extreme
        return False, trailing_extreme
    return False, trailing_extreme


class DualMaCrossoverTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-EMA crossover strategy.

    The legacy fixed ``order_quantity`` is replaced by managed capital-fraction
    sizing: ``initial_capital * leverage * order_fraction`` is the target opening
    notional, capped by Runtime current equity and existing exposure.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    fast_source: str = "OPEN"
    fast_length: PositiveInt = 14
    slow_source: str = "OPEN"
    slow_length: PositiveInt = 21
    trade_invert: bool = False
    take_profit_ticks: int = 1000
    stop_loss_ticks: PositiveInt = 200
    trailing_stop_ticks: int = 200
    trailing_offset_ticks: int = 0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.015013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.018


class DualMaCrossoverTrendTracking(Strategy):
    """Bar-based migration of FMZ strategy 436145."""

    def __init__(self, config: DualMaCrossoverTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        if min(
            config.take_profit_ticks,
            config.stop_loss_ticks,
            config.trailing_stop_ticks,
            config.trailing_offset_ticks,
        ) < 0:
            raise ValueError("Risk-control tick values cannot be negative")
        if config.stop_loss_ticks < 1:
            raise ValueError("stop_loss_ticks must be at least 1 so a loss exit always exists")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_length)
        self.slow_ema = ExponentialMovingAverage(config.slow_length)
        self.previous_direction: bool | None = None
        self.entry_price: float | None = None
        self.trailing_extreme: float | None = None
        self.pending_entry_side: OrderSide | None = None
        self._exit_pending = False
        self._pending_reversal: OrderSide | None = None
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def on_order_filled(self, event: OrderFilled) -> None:
        if self.pending_entry_side is not None and event.order_side == self.pending_entry_side:
            self.entry_price = event.last_px.as_double()
            self.trailing_extreme = None
            self.pending_entry_side = None

    def on_position_closed(self, event) -> None:
        """Reset exit state and open a pending reversal only once actually flat."""
        self.entry_price = None
        self.trailing_extreme = None
        side = self._pending_reversal
        if side is None or self._exit_pending or self._last_close is None:
            return
        if self._position() != "FLAT" or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._submit_entry(side, self._last_close)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        self.fast_ema.update_raw(source_value(bar, self.config.fast_source))
        self.slow_ema.update_raw(source_value(bar, self.config.slow_source))
        self._last_close = bar.close.as_double()
        if not self.fast_ema.initialized or not self.slow_ema.initialized:
            if trade and self._exit_pending:
                self._latch_risk_exit()
            return

        action, direction = crossover_action(
            self.previous_direction,
            self.fast_ema.value,
            self.slow_ema.value,
            self.config.trade_invert,
        )
        self.previous_direction = direction
        if not trade:
            return
        if self._exit_pending:
            self._latch_risk_exit()
            return
        # Risk exits run before the pending-order check so a pending order never masks a stop.
        if self._risk_exit_triggered(bar):
            self._latch_risk_exit()
            return
        if self._has_pending_orders():
            return
        self._pending_reversal = None
        if action == "LONG":
            self._switch_to(OrderSide.BUY)
        elif action == "SHORT":
            self._switch_to(OrderSide.SELL)

    def _latch_risk_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if self._position() != "FLAT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _risk_exit_triggered(self, bar: Bar) -> bool:
        side = self._position()
        if side == "FLAT" or self.instrument is None:
            return False
        entry = self._average_entry()
        if entry is None:
            return True
        should_exit, self.trailing_extreme = risk_exit_state(
            side=side,
            entry_price=entry,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            tick_size=self.instrument.price_increment.as_double(),
            take_profit_ticks=self.config.take_profit_ticks,
            stop_loss_ticks=self.config.stop_loss_ticks,
            trailing_stop_ticks=self.config.trailing_stop_ticks,
            trailing_offset_ticks=self.config.trailing_offset_ticks,
            trailing_extreme=self.trailing_extreme,
        )
        return should_exit

    def _average_entry(self) -> float | None:
        """Return the actual average fill price of the open position."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _switch_to(self, side: OrderSide) -> None:
        current = self._position()
        target = "LONG" if side == OrderSide.BUY else "SHORT"
        if current == target:
            return
        if current != "FLAT":
            # Close-then-open reversal: the replacement opening is sized only
            # after the reduce-only close has left the account flat.
            self._pending_reversal = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = None
        self._submit_entry(side, self._last_close)

    def _submit_entry(self, side: OrderSide, price: float | None) -> None:
        assert self.instrument is not None
        if price is None:
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.pending_entry_side = side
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.previous_direction = None
        self.entry_price = None
        self.trailing_extreme = None
        self.pending_entry_side = None
        self._exit_pending = False
        self._pending_reversal = None
        self._last_close = None
