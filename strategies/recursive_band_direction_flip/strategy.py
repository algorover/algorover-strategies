from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "recursive-band-direction-flip"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class _RecursiveClassicBands:
    """Alexgrover recursive bands with Classic volatility (|src - src[1]|)."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._scale = 2.0 / (length + 1.0)
        self._previous_src: float | None = None
        self._upper: float | None = None
        self._lower: float | None = None
        self._upper_history: deque[float] = deque(maxlen=8)
        self._lower_history: deque[float] = deque(maxlen=8)

    def update(self, src: float) -> tuple[float, float] | None:
        if self._previous_src is None:
            self._previous_src = src
            self._upper = src
            self._lower = src
            return None
        delta = abs(src - self._previous_src)
        self._previous_src = src
        prior_upper = self._upper if self._upper is not None else src
        prior_lower = self._lower if self._lower is not None else src
        upper = max(prior_upper, src) - self._scale * delta
        lower = min(prior_lower, src) + self._scale * delta
        self._upper = upper
        self._lower = lower
        self._upper_history.append(upper)
        self._lower_history.append(lower)
        return upper, lower

    def band_direction_ok(self, lookback: int, *, long_side: bool) -> bool:
        history = self._lower_history if long_side else self._upper_history
        if len(history) < lookback + 1:
            return False
        values = list(history)
        if long_side:
            return all(values[-1 - index] > values[-2 - index] for index in range(lookback))
        return all(values[-1 - index] < values[-2 - index] for index in range(lookback))


class RecursiveBandDirectionFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 260
    lookback: PositiveInt = 3
    band_direction_check: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class RecursiveBandDirectionFlip(Strategy):
    """Recursive classic bands with directional hold filter.

    FMZ index 5537 (递归带动量交易策略Recursive-Momentum-Trading-Strategy.md).
    Pine goes long when ``b >= low`` with lower band rising ``lookback`` bars; short
    when ``high >= a`` with upper band falling. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Changelog 2026-08-21: when both bands trigger same bar,
    prefer short (Pine runs Long then Short ``strategy.entry`` blocks).

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` 0.3 of initial capital x leverage 1 replaces the
    account-balance ``notional_fraction`` 0.3). A reversal closes the old side
    reduce-only first and opens the new side only once flat with nothing
    pending. Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it, or a position without an average entry (e.g. after a
    restart), cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RecursiveBandDirectionFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bands = _RecursiveClassicBands(int(config.length))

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending or (
            (is_long or is_short) and self._stop_required(bar, 1 if is_long else -1)
        ):
            self._latch_exit()
            return
        if long_signal is None or self._has_pending():
            return

        if long_signal and short_signal:
            short_signal = True
            long_signal = False
        close = bar.close.as_double()
        if long_signal:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._submit_entry_order(OrderSide.BUY, close)
        elif short_signal:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._submit_entry_order(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool | None]:
        close = bar.close.as_double()
        bands = self._bands.update(close)
        if bands is None:
            return None, None
        upper, lower = bands
        high = bar.high.as_double()
        low = bar.low.as_double()
        if not trade:
            return False, False

        lookback = int(self.config.lookback)
        if self.config.band_direction_check:
            long_ok = self._bands.band_direction_ok(lookback, long_side=True)
            short_ok = self._bands.band_direction_ok(lookback, long_side=False)
        else:
            long_ok = short_ok = True

        long_signal = lower >= low and long_ok
        short_signal = high >= upper and short_ok
        return long_signal, short_signal

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _submit_entry_order(self, side: OrderSide, price: float) -> bool:
        """Size one opening order through the managed decision, then submit it."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; the new side opens only once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open a deferred entry only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._submit_entry_order(side, price)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _stop_required(self, bar: Bar, side: int) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bands = _RecursiveClassicBands(int(self.config.length))
        self._exit_pending = False
        self._deferred_entry = None
