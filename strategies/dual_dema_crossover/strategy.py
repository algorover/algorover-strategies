from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _source_values(
    open_price: float,
    high: float,
    low: float,
    close: float,
) -> tuple[float, float, float]:
    """Return the three FMZ price sources: OHLC4, low, and close."""
    return ((open_price + high + low + close) / 4.0, low, close)


def _regime_signal(fast: float, medium: float, slow: float) -> tuple[bool, bool]:
    """Return the FMZ long and short regimes in that order."""
    return (fast > medium and fast > slow, fast < medium and fast < slow)


STRATEGY_SLUG = "dual-dema-crossover"


class _DoubleExponentialMovingAverage:
    """Compose two verified NautilusTrader EMA indicators into one DEMA."""

    def __init__(self, period: int) -> None:
        self._first = ExponentialMovingAverage(period)
        self._second = ExponentialMovingAverage(period)

    @property
    def initialized(self) -> bool:
        return self._first.initialized and self._second.initialized

    @property
    def value(self) -> float:
        return 2.0 * float(self._first.value) - float(self._second.value)

    def update_raw(self, value: float) -> None:
        self._first.update_raw(value)
        self._second.update_raw(float(self._first.value))


class DualDemaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 8
    medium_length: PositiveInt = 20
    long_length: PositiveInt = 63
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 126
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualDemaCrossover(Strategy):
    """Trade the FMZ DEMA 8/20/63 long and short regimes on daily bars.

    The fast DEMA uses OHLC4, the medium DEMA uses low, and the slow DEMA
    uses close. An opposite regime closes the current position reduce-only
    first; the new entry is deferred to ``on_position_closed`` and opens only
    once the account is flat with no pending orders.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending. After a stop the same-side regime
    must switch off before that side can be entered again.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualDemaCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not (
            int(config.short_length)
            < int(config.medium_length)
            < int(config.long_length)
        ):
            raise ValueError("DEMA lengths must be strictly increasing")

        self.instrument: Instrument | None = None
        self._fast_dema = _DoubleExponentialMovingAverage(int(config.short_length))
        self._medium_dema = _DoubleExponentialMovingAverage(int(config.medium_length))
        self._slow_dema = _DoubleExponentialMovingAverage(int(config.long_length))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._stopped_side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_demas(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        signal = self._update_demas(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if stop_hit:
            self._stopped_side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None:
            return
        long_signal, short_signal = signal
        if (self._stopped_side == OrderSide.BUY and not long_signal) or (
            self._stopped_side == OrderSide.SELL and not short_signal
        ):
            self._stopped_side = None
        if self._has_pending_orders():
            return

        close = bar.close.as_double()
        if long_signal and not is_long:
            self._reverse_or_enter(OrderSide.BUY, close, in_position)
        elif short_signal and not is_short:
            self._reverse_or_enter(OrderSide.SELL, close, in_position)

    def _reverse_or_enter(self, side: OrderSide, price: float, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side == self._stopped_side:
            return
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

    def _update_demas(self, bar: Bar) -> tuple[bool, bool] | None:
        sources = _source_values(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._fast_dema.update_raw(sources[0])
        self._medium_dema.update_raw(sources[1])
        self._slow_dema.update_raw(sources[2])
        if not (
            self._fast_dema.initialized
            and self._medium_dema.initialized
            and self._slow_dema.initialized
        ):
            return None
        return _regime_signal(
            self._fast_dema.value,
            self._medium_dema.value,
            self._slow_dema.value,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._order_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _order_quantity(self, price: float):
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
        self._stopped_side = None
        self._fast_dema = _DoubleExponentialMovingAverage(int(self.config.short_length))
        self._medium_dema = _DoubleExponentialMovingAverage(int(self.config.medium_length))
        self._slow_dema = _DoubleExponentialMovingAverage(int(self.config.long_length))
