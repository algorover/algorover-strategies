from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "dual-ema-bollinger-reversal"


class _ExponentialAverage:
    """Update an EMA using the recursive formula used by Pine Script."""

    def __init__(self, period: int) -> None:
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _SignalState:
    """Track source indicators and return a `(long_signal, short_signal)` pair."""

    def __init__(
        self,
        short_ema_period: int,
        long_ema_period: int,
        bb_length: int,
        bb_multiplier: float,
    ) -> None:
        self._short_ema = _ExponentialAverage(short_ema_period)
        self._long_ema = _ExponentialAverage(long_ema_period)
        self._closes: deque[float] = deque(maxlen=bb_length)
        self._bb_length = bb_length
        self._bb_multiplier = bb_multiplier
        self._previous_short_ema: float | None = None
        self._previous_long_ema: float | None = None
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None

    def update(self, close: float) -> tuple[bool, bool] | None:
        short_ema = self._short_ema.update(close)
        long_ema = self._long_ema.update(close)
        self._closes.append(close)
        if len(self._closes) < self._bb_length:
            self._remember_ema(short_ema, long_ema)
            self._previous_close = close
            return None

        basis = sum(self._closes) / self._bb_length
        variance = sum((value - basis) ** 2 for value in self._closes) / self._bb_length
        deviation = sqrt(variance)
        upper = basis + self._bb_multiplier * deviation
        lower = basis - self._bb_multiplier * deviation

        ema_crossover = (
            self._previous_short_ema is not None
            and self._previous_long_ema is not None
            and self._previous_short_ema <= self._previous_long_ema
            and short_ema > long_ema
        )
        ema_crossunder = (
            self._previous_short_ema is not None
            and self._previous_long_ema is not None
            and self._previous_short_ema >= self._previous_long_ema
            and short_ema < long_ema
        )
        upper_crossover = (
            self._previous_close is not None
            and self._previous_upper is not None
            and self._previous_close <= self._previous_upper
            and close > upper
        )
        lower_crossunder = (
            self._previous_close is not None
            and self._previous_lower is not None
            and self._previous_close >= self._previous_lower
            and close < lower
        )

        self._remember_ema(short_ema, long_ema)
        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower
        return ema_crossover or lower_crossunder, ema_crossunder or upper_crossover

    def _remember_ema(self, short_ema: float, long_ema: float) -> None:
        self._previous_short_ema = short_ema
        self._previous_long_ema = long_ema

    def reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._closes.clear()
        self._previous_short_ema = None
        self._previous_long_ema = None
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None


class DualEmaBollingerReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 50
    long_ema_period: PositiveInt = 200
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023


class DualEmaBollingerReversal(Strategy):
    """Flip long or short on EMA and Bollinger crossing signals.

    The strategy ports FMZ 442401. A signal opposite to the current net position
    closes that position reduce-only first; the new entry is deferred to
    ``on_position_closed`` and opens only once the account is flat with no
    pending orders (the source flips in one Pine ``strategy.entry``).

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the fixed ``trade_size`` is replaced by
    ``order_fraction``). The source has no exits besides reversals, so an added
    ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches
    the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualEmaBollingerReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            short_ema_period=int(config.short_ema_period),
            long_ema_period=int(config.long_ema_period),
            bb_length=int(config.bb_length),
            bb_multiplier=float(config.bb_multiplier),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._signals.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals.update(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending_orders():
            return
        long_signal, short_signal = signals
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
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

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
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._order_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals.reset()
