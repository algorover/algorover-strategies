from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "three-ema-trend-following-strategy"


def _trend_signals(
    previous: tuple[float, float, float],
    current: tuple[float, float, float],
) -> tuple[bool, bool]:
    """Return long and short signals from the direction of all three EMAs."""
    long_signal = all(value > prior for prior, value in zip(previous, current))
    short_signal = all(value < prior for prior, value in zip(previous, current))
    return long_signal, short_signal


def _stop_price(entry_price: float, stop_loss_pct: float, is_long: bool) -> float:
    """Return the fixed stop price measured from the average entry price."""
    multiplier = 1.0 - stop_loss_pct / 100.0 if is_long else 1.0 + stop_loss_pct / 100.0
    return entry_price * multiplier


class ThreeEmaTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema1_period: PositiveInt = 10
    ema2_period: PositiveInt = 20
    ema3_period: PositiveInt = 30
    long_only: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    use_stop_loss: bool = False
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00094


class ThreeEmaTrendFollowingStrategy(Strategy):
    """Follow the shared one-bar direction of three HLC3 exponential averages.

    FMZ strategy 431667 evaluates completed daily bars. A position remains open
    only while all three averages continue in its direction. Opposite signals
    reverse the position, unless long-only mode suppresses short entries. The
    optional stop is fixed at the configured percentage from average entry.
    """

    def __init__(self, config: ThreeEmaTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct <= 25.0:
            raise ValueError("stop_loss_pct must be in [0.1, 25]")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._emas = (
            ExponentialMovingAverage(config.ema1_period),
            ExponentialMovingAverage(config.ema2_period),
            ExponentialMovingAverage(config.ema3_period),
        )
        self._previous: tuple[float, float, float] | None = None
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        previous = self._previous
        current = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            # Completed-bar percent stop from the actual fill; always active (V3 backstop).
            self._latch_exit(True)
            return
        if previous is None or current is None or self._has_inflight_orders():
            return

        long_signal, short_signal = _trend_signals(previous, current)
        close = bar.close.as_double()
        if long_signal:
            self._set_position(OrderSide.BUY, close, is_long=is_long, is_short=is_short)
        elif short_signal and not self.config.long_only:
            self._set_position(OrderSide.SELL, close, is_long=is_long, is_short=is_short)
        else:
            self._set_position(None, close, is_long=is_long, is_short=is_short)

    def _update(self, bar: Bar) -> tuple[float, float, float] | None:
        """Update the HLC3 averages and return their values when all are ready."""
        hlc3 = (
            bar.high.as_double() + bar.low.as_double() + bar.close.as_double()
        ) / 3.0
        for ema in self._emas:
            ema.update_raw(hlc3)
        if not all(ema.initialized for ema in self._emas):
            return None
        current = tuple(float(ema.value) for ema in self._emas)
        self._previous = current
        return current

    def _set_position(
        self, target_side: OrderSide | None, price: float, *, is_long: bool, is_short: bool,
    ) -> None:
        already_targeted = (target_side == OrderSide.BUY and is_long) or (
            target_side == OrderSide.SELL and is_short
        )
        if already_targeted or (target_side is None and not (is_long or is_short)):
            return

        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            # Close reduce-only first; a new side opens only once flat.
            self._deferred_entry = None if target_side is None else (target_side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if target_side is not None:
            self._open(target_side, price)

    def _open(self, side: OrderSide, price: float) -> None:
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

    def on_position_opened(self, event) -> None:
        """Attach the source's optional fixed stop after an entry is filled."""
        if not self.config.use_stop_loss or self.instrument is None or self._exit_pending:
            return
        position = self.cache.position(event.position_id)
        if position is None:
            return
        is_long = position.is_long
        side = OrderSide.SELL if is_long else OrderSide.BUY
        trigger = _stop_price(
            float(position.avg_px_open),
            self.config.stop_loss_pct,
            is_long,
        )
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=position.quantity,
                trigger_price=self.instrument.make_price(trigger),
                reduce_only=True,
            ),
        )

    def on_position_closed(self, event) -> None:
        """Remove any protective order left after the position closes, then open a deferred reversal."""
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_opening_order():
            return
        self._open(*entry)

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _orders(self) -> list:
        return list(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        ) + list(
            self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._orders())

    def _has_opening_order(self) -> bool:
        """Non-reduce-only working orders; a protective stop still being cancelled does not count."""
        return any(not order.is_reduce_only for order in self._orders())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        for ema in self._emas:
            ema.reset()
        self._previous = None
