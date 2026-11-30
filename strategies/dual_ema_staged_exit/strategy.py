from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def ema_crossover_signal(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> int:
    """Return 1 for a bullish cross, -1 for a bearish cross, or 0."""
    if previous_fast <= previous_slow and current_fast > current_slow:
        return 1
    if previous_fast >= previous_slow and current_fast < current_slow:
        return -1
    return 0


def partial_exit_triggered(
    *,
    is_long: bool,
    close: float,
    entry_price: float,
    profit_target_ticks: int,
    price_increment: float,
) -> bool:
    """Return whether the close reached the source tick-based profit target."""
    target_distance = profit_target_ticks * price_increment
    if is_long:
        return close >= entry_price + target_distance
    return close <= entry_price - target_distance


STRATEGY_SLUG = "dual-ema-staged-exit"


def stop_hit(*, is_long: bool, avg_entry_price: float | None, low: float, high: float,
             stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not missed by float rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DualEmaStagedExitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 21
    partial_fraction: PositiveFloat = 0.5
    profit_target_ticks: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1279
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.16


class DualEmaStagedExit(Strategy):
    """Trade daily 9/21 EMA crosses with the source staged exit lifecycle.

    The first qualifying cross opens a position. Each bar that remains beyond
    the 200-tick target requests a staged reduction, matching Pine's repeated
    close condition. An opposite cross closes the remainder and only then makes
    the strategy eligible for a future entry.

    Managed runtime contract: one netting position. The opening is sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. The
    source's fixed 0.01-of-0.02 reduction becomes ``partial_fraction`` of the
    actual filled entry (position peak quantity), capped by the current actual
    position and submitted reduce-only. A ``stop_loss_pct`` stop from the actual
    average fill, checked on completed bars, latches a reduce-only exit until the
    strategy is flat with no working orders.
    """

    def __init__(self, config: DualEmaStagedExitConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.partial_fraction > 1.0:
            raise ValueError("partial_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_price: float | None = None
        self._in_trade = False
        self._is_long = False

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
            self._advance_emas(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        signal = self._advance_emas(close)
        if self._risk_exit(bar):
            return

        if signal > 0 and not self._in_trade and not self._has_pending_orders():
            if self._submit_entry(OrderSide.BUY, close):
                self._entry_price = close
                self._in_trade = True
                self._is_long = True
        if signal < 0 and not self._in_trade and not self._has_pending_orders():
            if self._submit_entry(OrderSide.SELL, close):
                self._entry_price = close
                self._in_trade = True
                self._is_long = False

        self._submit_partial_exit_if_due(close)

        if self._is_long and signal < 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_trade_state()
        if not self._is_long and signal > 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_trade_state()

    def _risk_exit(self, bar: Bar) -> bool:
        """Latch a reduce-only exit on a percent stop; no entry on this path."""
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if not self._exit_pending and (is_long or is_short):
            positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
            avg = float(positions[0].avg_px_open) if positions else None
            self._exit_pending = stop_hit(
                is_long=is_long,
                avg_entry_price=avg,
                low=bar.low.as_double(),
                high=bar.high.as_double(),
                stop_loss_pct=float(self.config.stop_loss_pct),
            )
        if not self._exit_pending:
            return False
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False
            self._clear_trade_state()
        return True

    def _advance_emas(self, close: float) -> int:
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        if not (self._fast_ema.initialized and self._slow_ema.initialized):
            return 0

        current_fast = float(self._fast_ema.value)
        current_slow = float(self._slow_ema.value)
        signal = 0
        if self._previous_fast is not None and self._previous_slow is not None:
            signal = ema_crossover_signal(
                self._previous_fast,
                self._previous_slow,
                current_fast,
                current_slow,
            )
        self._previous_fast = current_fast
        self._previous_slow = current_slow
        return signal

    def _submit_partial_exit_if_due(self, close: float) -> None:
        if not self._in_trade or self._entry_price is None or self.instrument is None:
            return
        if not partial_exit_triggered(
            is_long=self._is_long,
            close=close,
            entry_price=self._entry_price,
            profit_target_ticks=int(self.config.profit_target_ticks),
            price_increment=self.instrument.price_increment.as_double(),
        ):
            return

        if self._is_long and self.portfolio.is_net_long(self.config.instrument_id):
            self._submit_partial_exit(OrderSide.SELL)
        elif not self._is_long and self.portfolio.is_net_short(self.config.instrument_id):
            self._submit_partial_exit(OrderSide.BUY)

    def _partial_exit_quantity(self) -> Quantity | None:
        """``partial_fraction`` of the actual filled entry, capped by the current position."""
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        current = float(positions[0].quantity)
        peak = float(getattr(positions[0], "peak_qty", current) or current)
        target = min(current, peak * float(self.config.partial_fraction))
        try:
            quantity = self.instrument.make_qty(target, round_down=True)
        except ValueError:
            quantity = None
        if quantity is None or float(quantity) <= 0.0:
            # Rounding left nothing to reduce: close the remaining actual position instead.
            return positions[0].quantity
        return quantity

    def _submit_partial_exit(self, order_side: OrderSide) -> None:
        quantity = self._partial_exit_quantity()
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _submit_entry(self, order_side: OrderSide, price: float) -> bool:
        quantity = self._entry_quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )
        return True

    def _entry_quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        assert self.instrument is not None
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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_trade_state(self) -> None:
        self._entry_price = None
        self._in_trade = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._is_long = False
        self._exit_pending = False
        self._clear_trade_state()
