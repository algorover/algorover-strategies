from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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

STRATEGY_SLUG = "momentum-filtering-moving-average"


def filtered_cmo_position(
    changes: list[float],
    filter_threshold: float,
    top_band: float,
    low_band: float,
    previous_position: int,
) -> tuple[float | None, int]:
    """Return the filtered CMO and persistent Pine position state.

    The CMO excludes changes whose absolute value is equal to or below the
    threshold. A window without qualifying changes produces no CMO value and
    retains the previous position, matching the source's recursive state.
    """
    filtered = [change if abs(change) > filter_threshold else 0.0 for change in changes]
    absolute_sum = sum(abs(change) for change in filtered)
    if absolute_sum == 0.0:
        return None, previous_position

    cmo = 100.0 * sum(filtered) / absolute_sum
    if cmo > top_band:
        return cmo, 1
    if cmo < low_band:
        return cmo, -1
    return cmo, previous_position


class MomentumFilteringMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 9
    filter_threshold: PositiveFloat = 3.0
    top_band: PositiveFloat = 70.0
    low_band: float = -70.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MomentumFilteringMovingAverage(Strategy):
    """Trade the persistent direction of a threshold-filtered CMO.

    FMZ strategy 435105 uses hourly closes. Changes no larger than the filter
    are ignored, and the last long or short state persists while CMO remains
    between the two bands. The optional reverse flag preserves the source's
    direction inversion behavior.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy balance notional_fraction
    maps to ``leverage x order_fraction`` of ``initial_capital``). A reversal closes the
    old side reduce-only first and opens the new side only from ``on_position_closed``
    once flat with no pending orders. The source has no loss exit, so a
    ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is checked on
    every completed bar; it cancels open orders and closes reduce-only, latching until
    actually flat with nothing pending. A net position without a strategy position
    record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, avg_px_open stop and exit latch.
    """

    def __init__(self, config: MomentumFilteringMovingAverageConfig) -> None:
        super().__init__(config)
        if config.low_band >= 0.0:
            raise ValueError("low_band must be negative")
        if config.top_band <= 0.0:
            raise ValueError("top_band must be positive")
        if config.low_band >= config.top_band:
            raise ValueError("low_band must be below top_band")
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
        self._closes: deque[float] = deque(maxlen=int(config.length) + 1)
        self._source_position = 0
        self._signal_position = 0
        self._cmo: float | None = None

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
            self._update_target(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._advance(bar)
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
        long_signal, short_signal = signals
        close = bar.close.as_double()
        if long_signal and not is_long:
            self._open_or_defer(OrderSide.BUY, close, reverse=is_short)
        elif short_signal and not is_short:
            self._open_or_defer(OrderSide.SELL, close, reverse=is_long)

    def _open_or_defer(self, side: OrderSide, price: float, *, reverse: bool) -> None:
        if reverse:
            # Close first; the new side opens only once flat (on_position_closed).
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Update the persistent target and return ``(long_target, short_target)``."""
        target = self._update_target(bar)
        return target == 1, target == -1

    def _update_target(self, bar: Bar) -> int:
        self._closes.append(bar.close.as_double())
        length = int(self.config.length)
        if len(self._closes) < length + 1:
            return self._signal_position

        closes = list(self._closes)
        changes = [closes[index] - closes[index - 1] for index in range(1, len(closes))]
        self._cmo, self._source_position = filtered_cmo_position(
            changes=changes,
            filter_threshold=float(self.config.filter_threshold),
            top_band=float(self.config.top_band),
            low_band=float(self.config.low_band),
            previous_position=self._source_position,
        )
        self._signal_position = -self._source_position if self.config.reverse else self._source_position
        return self._signal_position

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._source_position = 0
        self._signal_position = 0
        self._cmo = None
        self._exit_pending = False
        self._deferred_entry = None
