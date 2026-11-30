from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-rsi-trading-strategy"


def crossed_above(previous: float, current: float, level: float) -> bool:
    """Return Pine-compatible crossover semantics for a fixed level."""
    return previous <= level and current > level


def crossed_below(previous: float, current: float, level: float) -> bool:
    """Return Pine-compatible crossunder semantics for a fixed level."""
    return previous >= level and current < level


def crossed_series_above(
    previous_left: float | None,
    left: float,
    previous_right: float | None,
    right: float | None,
) -> bool:
    """Return crossover semantics for two series, including Pine na handling."""
    if previous_left is None or previous_right is None or right is None:
        return False
    return previous_left <= previous_right and left > right


def crossed_series_below(
    previous_left: float | None,
    left: float,
    previous_right: float | None,
    right: float | None,
) -> bool:
    """Return crossunder semantics for two series, including Pine na handling."""
    if previous_left is None or previous_right is None or right is None:
        return False
    return previous_left >= previous_right and left < right


def entry_signals(
    *,
    previous_rsi: float,
    rsi: float,
    oversold_level: float,
    overbought_level: float,
) -> tuple[bool, bool]:
    """Return the source long and short entry signals in that order."""
    return (
        crossed_above(previous_rsi, rsi, oversold_level),
        crossed_below(previous_rsi, rsi, overbought_level),
    )


def exit_signals(
    *,
    is_long: bool,
    previous_rsi: float,
    rsi: float,
    previous_close: float | None,
    close: float,
    previous_trailing_stop: float | None,
    trailing_stop: float | None,
    oversold_level: float,
    overbought_level: float,
    profit_target_percentage: float,
) -> tuple[bool, bool, bool]:
    """Return RSI, trailing, and price-change exits in source evaluation order."""
    if is_long:
        rsi_exit = crossed_above(previous_rsi, rsi, overbought_level)
        trailing_exit = crossed_series_above(
            previous_close,
            close,
            previous_trailing_stop,
            trailing_stop,
        )
        price_change_exit = (
            previous_close is not None
            and close - previous_close > profit_target_percentage / 100.0
        )
    else:
        rsi_exit = crossed_below(previous_rsi, rsi, oversold_level)
        trailing_exit = crossed_series_below(
            previous_close,
            close,
            previous_trailing_stop,
            trailing_stop,
        )
        price_change_exit = (
            previous_close is not None
            and close - previous_close < -profit_target_percentage / 100.0
        )
    return rsi_exit, trailing_exit, price_change_exit


class DynamicRsiTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 441010."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    trailing_stop_percentage: PositiveFloat = 3.0
    profit_target_percentage: PositiveFloat = 20.0
    oversold_level: float = 30.0
    overbought_level: float = 70.0
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class DynamicRsiTradingStrategy(Strategy):
    """Bidirectional RSI strategy preserving the source bar-close behavior.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the former fixed one-unit size maps to ``order_fraction``).
    An opposite entry no longer adds the open quantity to one netting order: it closes the
    open position reduce-only first and opens the new side only in ``on_position_closed``
    once flat with no pending orders. A same-side entry while already positioned does not
    add. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when
    a completed bar breaches the percentage from the actual average entry price; stop and
    signal exits latch (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicRsiTradingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_rsi: float | None = None
        self._previous_close: float | None = None
        self._trailing_stop: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        current_rsi = self.rsi.value * 100.0 if self.rsi.initialized else None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        previous_trailing_stop = self._trailing_stop
        if is_long:
            self._trailing_stop = close * (
                1.0 - self.config.trailing_stop_percentage / 100.0
            )
        elif is_short:
            self._trailing_stop = close * (
                1.0 + self.config.trailing_stop_percentage / 100.0
            )

        if allow_orders:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None
            in_position = is_long or is_short
            stop_hit = in_position and self._stop_hit(
                bar.high.as_double(), bar.low.as_double(), is_long=is_long,
            )
            if self._exit_pending or stop_hit:
                if self._latch_exit(in_position):
                    allow_orders = False
                else:
                    is_long = is_short = False

        if (
            allow_orders
            and current_rsi is not None
            and self._previous_rsi is not None
        ):
            enter_long, enter_short = entry_signals(
                previous_rsi=self._previous_rsi,
                rsi=current_rsi,
                oversold_level=self.config.oversold_level,
                overbought_level=self.config.overbought_level,
            )
            long_exit = is_long and any(
                exit_signals(
                    is_long=True,
                    previous_rsi=self._previous_rsi,
                    rsi=current_rsi,
                    previous_close=self._previous_close,
                    close=close,
                    previous_trailing_stop=previous_trailing_stop,
                    trailing_stop=self._trailing_stop,
                    oversold_level=self.config.oversold_level,
                    overbought_level=self.config.overbought_level,
                    profit_target_percentage=self.config.profit_target_percentage,
                )
            )
            short_exit = is_short and any(
                exit_signals(
                    is_long=False,
                    previous_rsi=self._previous_rsi,
                    rsi=current_rsi,
                    previous_close=self._previous_close,
                    close=close,
                    previous_trailing_stop=previous_trailing_stop,
                    trailing_stop=self._trailing_stop,
                    oversold_level=self.config.oversold_level,
                    overbought_level=self.config.overbought_level,
                    profit_target_percentage=self.config.profit_target_percentage,
                )
            )
            self._act(
                enter_long=enter_long, enter_short=enter_short, is_long=is_long,
                is_short=is_short, signal_exit=long_exit or short_exit, price=close,
            )

        self._previous_rsi = current_rsi
        self._previous_close = close

    def _act(
        self,
        *,
        enter_long: bool,
        enter_short: bool,
        is_long: bool,
        is_short: bool,
        signal_exit: bool,
        price: float,
    ) -> None:
        """Apply source entries and exits with close-then-open reversals."""
        side = OrderSide.BUY if enter_long else (OrderSide.SELL if enter_short else None)
        if side == OrderSide.BUY and is_short or side == OrderSide.SELL and is_long:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal_exit:
            self._latch_exit(True)
            return
        if side is not None and not (is_long or is_short) and not self._has_pending_orders():
            self._submit_entry(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _submit_entry(self, order_side: OrderSide, price: float) -> None:
        """Submit one managed-size market entry."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=order_side,
            quantity=quantity,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._previous_rsi = None
        self._previous_close = None
        self._trailing_stop = None
        self._exit_pending = False
        self._deferred_entry = None
