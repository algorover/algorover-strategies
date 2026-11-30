from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-breakout-strategy"


def _source_signals(
    previous_uptrend: bool | None,
    previous_downtrend: bool | None,
    close: float,
    upper_band: float,
    lower_band: float,
) -> tuple[bool, bool, bool, bool]:
    """Return current trend flags followed by the source long and short signals."""
    is_uptrend = close > lower_band
    is_downtrend = close < upper_band
    trend_changed = (
        previous_uptrend is not None
        and previous_downtrend is not None
        and (
            (previous_uptrend and is_downtrend)
            or (previous_downtrend and is_uptrend)
        )
    )
    return (
        is_uptrend,
        is_downtrend,
        is_uptrend and trend_changed,
        is_downtrend and trend_changed,
    )


def _fixed_point_exit_hit(
    *,
    entry_price: float,
    high: float,
    low: float,
    is_long: bool,
    target_points: float,
    stop_loss_points: float,
) -> bool:
    """Return whether the completed bar reached either fixed-point exit."""
    if is_long:
        return (
            low <= entry_price - stop_loss_points
            or high >= entry_price + target_points
        )
    return (
        high >= entry_price + stop_loss_points
        or low <= entry_price - target_points
    )


class SupertrendBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 10
    multiplier: PositiveFloat = 3.0
    target_points: PositiveFloat = 100.0
    stop_loss_points: PositiveFloat = 50.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class SupertrendBreakoutStrategy(Strategy):
    """Trade the FMZ channel signals with fixed-point profit and stop exits.

    The source can make both conditions true on the same bar. Its short entry
    follows its long entry, so short is the final requested direction.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the fixed ``trade_size`` of 1 unit). A signal
    against an open position closes it reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    fixed-point stop/target from the actual average entry, or an open position without a
    strategy position record, cancels orders and latches reduce-only closes until flat.
    ``on_stop`` cancels orders and closes reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    fixed-point exit latch, restart protection and shutdown close.
    """

    def __init__(self, config: SupertrendBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_points < 0.01:
            raise ValueError("stop_loss_points must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self.atr = AverageTrueRange(config.atr_length, ma_type=MovingAverageType.WILDER)
        self._previous_uptrend: bool | None = None
        self._previous_downtrend: bool | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_signal, short_signal = self._update(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if not self.atr.initialized or self._has_inflight_order():
            return

        # Preserve the source statement order when both entry conditions are true.
        desired_side = (
            OrderSide.SELL
            if short_signal
            else OrderSide.BUY if long_signal else None
        )
        close = bar.close.as_double()
        if (is_long and desired_side == OrderSide.SELL) or (
            is_short and desired_side == OrderSide.BUY
        ):
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (desired_side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if not is_long and not is_short and desired_side is not None:
            self._enter(desired_side, close)
            return

        self._apply_fixed_point_exit(bar, is_long=is_long, is_short=is_short)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        if not self.atr.initialized:
            return False, False

        hlc3 = (high + low + close) / 3.0
        upper_band = hlc3 + self.config.multiplier * self.atr.value
        lower_band = hlc3 - self.config.multiplier * self.atr.value
        is_uptrend, is_downtrend, long_signal, short_signal = _source_signals(
            self._previous_uptrend,
            self._previous_downtrend,
            close,
            upper_band,
            lower_band,
        )
        self._previous_uptrend = is_uptrend
        self._previous_downtrend = is_downtrend
        return long_signal, short_signal

    def _apply_fixed_point_exit(self, bar: Bar, *, is_long: bool, is_short: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not is_long and not is_short:
            return
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(True)
            return
        entry_price = float(positions[0].avg_px_open)
        high = bar.high.as_double()
        low = bar.low.as_double()
        if _fixed_point_exit_hit(
            entry_price=entry_price,
            high=high,
            low=low,
            is_long=is_long,
            target_points=self.config.target_points,
            stop_loss_points=self.config.stop_loss_points,
        ):
            self._latch_exit(True)

    def _has_inflight_order(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.atr.reset()
        self._previous_uptrend = None
        self._previous_downtrend = None
