from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "logarithmic-weighted-moving-average"


class _WeightedMovingAverage:
    """Calculate a Pine-compatible WMA over a fixed rolling window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.denominator = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        """Return the newest WMA, or None until the window is complete."""
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum((index + 1) * item for index, item in enumerate(self.values)) / self.denominator


class LogarithmicWeightedMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_wma_period: PositiveInt = 5
    long_wma_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class LogarithmicWeightedMovingAverage(Strategy):
    """Trade crossovers between short and long WMAs of logarithmic closes.

    Signals are evaluated once per completed source bar. An opposite crossover
    reverses the net position, matching Pine strategy entry reversal behavior.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite crossover closes the
    open position reduce-only first and defers the new side until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a signal
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending; no entry on
    that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (legacy fixed 1 ETH
    mapped to order_fraction), close-then-open reversal, stop_loss_pct and exit latch.
    """

    def __init__(self, config: LogarithmicWeightedMovingAverageConfig) -> None:
        super().__init__(config)
        if config.short_wma_period >= config.long_wma_period:
            raise ValueError("Short WMA period must be less than long WMA period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_wma = _WeightedMovingAverage(int(config.short_wma_period))
        self._long_wma = _WeightedMovingAverage(int(config.long_wma_period))
        self._previous_short: float | None = None
        self._previous_long: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._submit_market(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_market(side, price)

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

    def _advance(self, close: float) -> tuple[bool, bool]:
        """Update both WMAs and return the current long and short signals."""
        if close <= 0.0:
            raise ValueError("Close price must be positive for logarithmic transformation")
        log_close = log(close)
        short_value = self._short_wma.update(log_close)
        long_value = self._long_wma.update(log_close)
        long_signal = (
            self._previous_short is not None
            and self._previous_long is not None
            and short_value is not None
            and long_value is not None
            and self._previous_short <= self._previous_long
            and short_value > long_value
        )
        short_signal = (
            self._previous_short is not None
            and self._previous_long is not None
            and short_value is not None
            and long_value is not None
            and self._previous_short >= self._previous_long
            and short_value < long_value
        )
        if short_value is not None:
            self._previous_short = short_value
        if long_value is not None:
            self._previous_long = long_value
        return long_signal, short_signal

    def _submit_market(self, side: OrderSide, price: float) -> None:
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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_wma = _WeightedMovingAverage(int(self.config.short_wma_period))
        self._long_wma = _WeightedMovingAverage(int(self.config.long_wma_period))
        self._previous_short = None
        self._previous_long = None
        self._exit_pending = False
        self._deferred_entry = None
