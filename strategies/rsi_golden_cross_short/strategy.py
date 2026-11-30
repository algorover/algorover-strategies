from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "rsi-golden-cross-short"


def _entry_side(
    open_price: float,
    close_price: float,
    smoothed_true_range: float,
    atr_multiplier: float,
    fast_rsi: float,
    slow_rsi: float,
) -> OrderSide | None:
    """Return the FMZ entry direction for a completed source bar."""
    upper_band = close_price + smoothed_true_range * atr_multiplier
    lower_band = close_price - smoothed_true_range * atr_multiplier
    if open_price < lower_band and fast_rsi > slow_rsi:
        return OrderSide.BUY
    if open_price > upper_band and fast_rsi < slow_rsi:
        return OrderSide.SELL
    return None


class _WeightedTrueRange:
    """Track Pine WMA of true range with newest observation weighted highest."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    @property
    def value(self) -> float:
        denominator = self.period * (self.period + 1) / 2
        return sum((index + 1) * value for index, value in enumerate(self._values)) / denominator

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._values.append(true_range)
        self._previous_close = close

    def reset(self) -> None:
        self._values.clear()
        self._previous_close = None


class RsiGoldenCrossShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    fast_ema_period: PositiveInt = 5
    slow_ema_period: PositiveInt = 21
    fast_rsi_period: PositiveInt = 40
    slow_rsi_period: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class RsiGoldenCrossShort(Strategy):
    """Hourly ATR-band and dual-RSI long/short strategy from FMZ 442547.

    The source computes EMA crossover values for chart markers, but its orders
    do not reference them. It also computes stop and take-profit prices without
    submitting exit orders. This port therefore preserves the actual order
    behavior: band and RSI conditions enter or reverse.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The account-balance ``notional_fraction`` is
      replaced by the shared capital-fraction decision against the Runtime exposure
      snapshot. A reversal closes reduce-only first and opens the new side only in
      ``on_position_closed`` once flat with no pending orders. Added ``stop_loss_pct``
      from the actual average entry on completed bars with a persistent exit latch; a
      position without a strategy position record (restart) is closed through the latch.
    """

    def __init__(self, config: RsiGoldenCrossShortConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_rsi = RelativeStrengthIndex(
            int(config.fast_rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._slow_rsi = RelativeStrengthIndex(
            int(config.slow_rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._true_range = _WeightedTrueRange(int(config.atr_period))
        self._exit_pending = False
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self._stopping = False

    def on_start(self) -> None:
        self._stopping = False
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        side = self._signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry_side = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        self._set_position(side, bar.close.as_double(), opposite_open=is_long or is_short)

    def _signal(self, bar: Bar) -> OrderSide | None:
        """Advance the indicators and return the source entry side for this bar."""
        self._advance(bar)
        if not (
            self._true_range.initialized
            and self._fast_rsi.initialized
            and self._slow_rsi.initialized
        ):
            return None
        return _entry_side(
            open_price=bar.open.as_double(),
            close_price=bar.close.as_double(),
            smoothed_true_range=self._true_range.value,
            atr_multiplier=float(self.config.atr_multiplier),
            fast_rsi=float(self._fast_rsi.value),
            slow_rsi=float(self._slow_rsi.value),
        )

    def _advance(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._true_range.update(bar.high.as_double(), bar.low.as_double(), close)
        self._fast_rsi.update_raw(close)
        self._slow_rsi.update_raw(close)

    def _set_position(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        """Close any opposite position first; open only once flat (see on_position_closed)."""
        if opposite_open:
            self._pending_entry_side = side
            self._pending_entry_price = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Submit a deferred flip only after the prior position is flat."""
        if self._stopping or self._pending_entry_side is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        self._pending_entry_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._pending_entry_price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
        """
        self._exit_pending = True
        self._pending_entry_side = None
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
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
        self._stopping = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_rsi.reset()
        self._slow_rsi.reset()
        self._true_range.reset()
        self._exit_pending = False
        self._pending_entry_side = None
        self._pending_entry_price = 0.0
        self._stopping = False
