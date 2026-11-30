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


STRATEGY_SLUG = "swan-spike-ema144-flip"

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def stop_loss_hit(side: int, high: float, low: float, average: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar reached the percent stop from the average fill.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if side == 0 or average <= 0.0:
        return False
    if side > 0:
        return low * 100.0 <= average * (100.0 - stop_loss_pct)
    return high * 100.0 >= average * (100.0 + stop_loss_pct)


class SwanSpikeEma144FlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    spike_threshold: PositiveFloat = 0.0191
    ema_fast_length: PositiveInt = 144
    ema_slow_length: PositiveInt = 169
    max_pyramid_legs: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SwanSpikeEma144Flip(Strategy):
    """Black/white swan spike entries with EMA144/169 trend closes.

    FMZ index 5647 (震荡反转CAT策略Reversal-Fluctuation-CAT-Strategy.md).
    Short on ``abs(close-open)/close > threshold`` with bearish bar; long on
    bullish spike bar. Close short on ``crossover(ema144, ema169)``; close long
    on ``crossunder(ema144, ema169)``. Pine ``pyramiding=3`` capped via leg
    counter. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Review 2026-08-21: opposite spike may add/reverse while the other side is open; do not
    block entries with ``not is_long`` / ``not is_short``.

    Changelog 2026-09-26: Strategy Refactor V3. Every leg (at most
    ``max_pyramid_legs`` per side, as in the source) is sized separately by the
    shared managed capital-fraction decision with the Runtime exposure snapshot,
    which counts the open legs and reserved opening orders; ``order_fraction``
    replaces the account-balance ``notional_fraction``. An entry on a bar that also
    closed a position (EMA close or reversal) is deferred until
    ``on_position_closed`` proves the account flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` from the actual average fill is checked on
    completed bars; it cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: SwanSpikeEma144FlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_pyramid_legs) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema144 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema169 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._prev_ema144: float | None = None
        self._prev_ema169: float | None = None
        self._long_legs = 0
        self._short_legs = 0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signals is None:
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        side = 1 if is_long else -1 if is_short else 0
        stop_now = stop_loss_hit(
            side,
            bar.high.as_double(),
            bar.low.as_double(),
            self._average_entry(),
            float(self.config.stop_loss_pct),
        )
        if stop_now or self._exit_pending:
            if self._latch_exit(side != 0) or stop_now:
                return
            is_long = is_short = False
        if self._has_pending():
            return
        long_entry, short_entry, long_close, short_close = signals
        closed = False

        if short_close and is_short:
            self._close_position()
            self._short_legs = 0
            is_short = False
            closed = True
        if long_close and is_long:
            self._close_position()
            self._long_legs = 0
            is_long = False
            closed = True

        max_legs = int(self.config.max_pyramid_legs)
        if short_entry and self._short_legs < max_legs:
            if is_long:
                self._close_position()
                self._long_legs = 0
                closed = True
            self._open_or_defer(OrderSide.SELL, close, closed)
        elif long_entry and self._long_legs < max_legs:
            if is_short:
                self._close_position()
                self._short_legs = 0
                closed = True
            self._open_or_defer(OrderSide.BUY, close, closed)

        if self.portfolio.is_flat(instrument_id) and self._deferred_entry is None:
            self._long_legs = 0
            self._short_legs = 0

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _open_or_defer(self, side: OrderSide, close: float, closed: bool) -> None:
        """Open now, or after the reduce-only close of this bar proves the account flat."""
        if closed:
            self._deferred_entry = (side, close)
            return
        self._enter_leg(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._long_legs = 0
        self._short_legs = 0
        self._enter_leg(side, close)

    def _enter_leg(self, side: OrderSide, close: float) -> None:
        if not self._enter(side, close):
            return
        if side == OrderSide.SELL:
            self._short_legs += 1
        else:
            self._long_legs += 1

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._long_legs = 0
        self._short_legs = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        spike = abs(close - open_) / close if close != 0.0 else 0.0
        threshold = float(self.config.spike_threshold)

        self._ema144.update_raw(close)
        self._ema169.update_raw(close)
        if not self._ema144.initialized or not self._ema169.initialized:
            return None

        ema144 = float(self._ema144.value)
        ema169 = float(self._ema169.value)
        prev144 = self._prev_ema144
        prev169 = self._prev_ema169

        long_entry = short_entry = long_close = short_close = False
        if trade:
            if spike > threshold and close < open_:
                short_entry = True
            if spike > threshold and close > open_:
                long_entry = True
            if prev144 is not None and prev169 is not None:
                short_close = _crossed_over(prev144, prev169, ema144, ema169)
                long_close = _crossed_under(prev144, prev169, ema144, ema169)

        self._prev_ema144 = ema144
        self._prev_ema169 = ema169
        if not trade:
            return None
        return long_entry, short_entry, long_close, short_close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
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

    def _qty(self, price: float):
        """Size one leg from the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema144.reset()
        self._ema169.reset()
        self._prev_ema144 = None
        self._prev_ema169 = None
        self._long_legs = 0
        self._short_legs = 0
        self._exit_pending = False
        self._deferred_entry = None
