from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "dual-reversal-momentum-index"


class DualReversalMomentumIndexConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the source SMI extreme-zone reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    percent_k_length: PositiveInt = 5
    percent_d_length: PositiveInt = 3
    smi_limit: PositiveFloat = 50.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


def evaluate_signals(
    *,
    smi_signal: float,
    smi_limit: float,
    open_price: float,
    close_price: float,
    body_average: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long exit, and short exit signals."""

    body = abs(close_price - open_price)
    want_long = smi_signal < -smi_limit and close_price < open_price
    want_short = smi_signal > smi_limit and close_price > open_price
    large_body = body > body_average / 2.0
    exit_long = close_price > open_price and large_body
    exit_short = close_price < open_price and large_body
    return want_long, want_short, exit_long, exit_short


class DualReversalMomentumIndex(Strategy):
    """Trade source-compatible SMI extremes and candle-body exits on bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite-signal reversal closes reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders; each entry is sized afresh instead of reusing the source's carried lot.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price and latches
    (cancel open orders, keep closing) until flat with nothing pending; the stopped side is
    not re-entered until its entry condition has been false on a bar.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (capital_pct replaced by
    order_fraction), close-then-open reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualReversalMomentumIndexConfig) -> None:
        super().__init__(config)
        if config.smi_limit > 100.0:
            raise ValueError("smi_limit must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._high_lows: deque[tuple[float, float]] = deque(
            maxlen=config.percent_k_length,
        )
        self._bodies: deque[float] = deque(maxlen=10)
        smooth = config.percent_d_length
        self._relative_ema_1 = ExponentialMovingAverage(smooth)
        self._relative_ema_2 = ExponentialMovingAverage(smooth)
        self._range_ema_1 = ExponentialMovingAverage(smooth)
        self._range_ema_2 = ExponentialMovingAverage(smooth)
        self._signal_ema = ExponentialMovingAverage(smooth)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_side = 0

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        values = self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_side = 1 if is_long else -1
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if values is None or self._has_pending():
            return

        smi_signal, body_average = values
        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        want_long, want_short, exit_long, exit_short = evaluate_signals(
            smi_signal=smi_signal,
            smi_limit=float(self.config.smi_limit),
            open_price=open_price,
            close_price=close_price,
            body_average=body_average,
        )
        if (self._blocked_side == 1 and not want_long) or (
            self._blocked_side == -1 and not want_short
        ):
            self._blocked_side = 0
        can_long = self.config.allow_long and self._blocked_side != 1
        can_short = self.config.allow_short and self._blocked_side != -1

        if is_long:
            if want_short:
                if can_short:
                    self._defer_flip(OrderSide.SELL, close_price)
                else:
                    self._close_position()
            elif exit_long:
                self._close_position()
            return

        if is_short:
            if want_long:
                if can_long:
                    self._defer_flip(OrderSide.BUY, close_price)
                else:
                    self._close_position()
            elif exit_short:
                self._close_position()
            return

        if want_long and can_long:
            self._enter(OrderSide.BUY, close_price)
        elif want_short and can_short:
            self._enter(OrderSide.SELL, close_price)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self._close_position()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
            self._close_position()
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

    def _update(self, bar: Bar) -> tuple[float, float] | None:
        """Update the source indicator chain and return signal plus body average."""

        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        self._high_lows.append((high, low))
        self._bodies.append(abs(close - open_price))
        if len(self._high_lows) < self.config.percent_k_length:
            return None

        highest = max(item[0] for item in self._high_lows)
        lowest = min(item[1] for item in self._high_lows)
        price_range = highest - lowest
        relative = close - (highest + lowest) / 2.0
        self._relative_ema_1.update_raw(relative)
        self._range_ema_1.update_raw(price_range)
        if not self._relative_ema_1.initialized or not self._range_ema_1.initialized:
            return None

        self._relative_ema_2.update_raw(self._relative_ema_1.value)
        self._range_ema_2.update_raw(self._range_ema_1.value)
        if not self._relative_ema_2.initialized or not self._range_ema_2.initialized:
            return None

        denominator = self._range_ema_2.value / 2.0
        smi = 0.0 if denominator == 0.0 else self._relative_ema_2.value / denominator * 100.0
        self._signal_ema.update_raw(smi)
        if not self._signal_ema.initialized or len(self._bodies) < 10:
            return None

        body_average = sum(self._bodies) / len(self._bodies)
        return self._signal_ema.value, body_average

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._high_lows.clear()
        self._bodies.clear()
        self._relative_ema_1.reset()
        self._relative_ema_2.reset()
        self._range_ema_1.reset()
        self._range_ema_2.reset()
        self._signal_ema.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_side = 0
