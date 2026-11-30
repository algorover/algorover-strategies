from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-moving-average-trend-following-rsi-confirmation"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


def ema_rsi_signals(
    previous_short_ema: float,
    previous_long_ema: float,
    short_ema: float,
    long_ema: float,
    rsi: float,
    confirmation_level: int,
) -> tuple[bool, bool]:
    """Return the source-compatible long and short signals for one closed bar."""
    long_signal = (
        previous_short_ema <= previous_long_ema
        and short_ema > long_ema
        and rsi > confirmation_level
    )
    short_signal = (
        previous_short_ema >= previous_long_ema
        and short_ema < long_ema
        and rsi < confirmation_level
    )
    return long_signal, short_signal


def stop_loss_prices(position_average_price: float, stop_loss_percent: float) -> tuple[float, float]:
    """Return the long and short display levels calculated by the FMZ source."""
    ratio = stop_loss_percent / 100.0
    return position_average_price * (1.0 - ratio), position_average_price * (1.0 + ratio)


class DynamicMovingAverageTrendFollowingRsiConfirmationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 9
    long_ema_period: PositiveInt = 21
    rsi_period: PositiveInt = 14
    confirmation_rsi: PositiveInt = 50
    stop_loss_percent: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DynamicMovingAverageTrendFollowingRsiConfirmation(Strategy):
    """Daily EMA crossover strategy with RSI confirmation.

    The FMZ source enters long after the 9 EMA crosses above the 21 EMA while
    RSI(14) is above 50, and enters short on the mirrored condition. An opposite
    entry reverses the current net position. The source only draws its
    ``stop_loss_percent`` levels; the V3 migration makes that level an executable
    loss exit checked on completed bars from the actual average fill.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. A reversal closes the open side reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. Stop exits latch a reduce-only close until flat.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces balance-based
    ``notional_fraction``; close-then-open reversal; executable stop_loss_percent and exit latch.
    """

    def __init__(self, config: DynamicMovingAverageTrendFollowingRsiConfirmationConfig) -> None:
        super().__init__(config)
        if config.confirmation_rsi > 100:
            raise ValueError("confirmation_rsi must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_period))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._previous_short_ema: float | None = None
        self._previous_long_ema: float | None = None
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
        signals = self._advance(bar, trade=True)
        blocked, is_long, is_short = self._guard(bar)
        if blocked or signals is None:
            return
        long_signal, short_signal = signals
        side = OrderSide.BUY if long_signal else OrderSide.SELL if short_signal else None
        if side is None:
            return
        self._route(side, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        previous_short_ema = self._previous_short_ema
        previous_long_ema = self._previous_long_ema

        self._short_ema.handle_bar(bar)
        self._long_ema.handle_bar(bar)
        self._rsi.handle_bar(bar)
        if not self._short_ema.initialized or not self._long_ema.initialized or not self._rsi.initialized:
            return None

        short_ema = float(self._short_ema.value)
        long_ema = float(self._long_ema.value)
        self._previous_short_ema = short_ema
        self._previous_long_ema = long_ema
        if not trade or previous_short_ema is None or previous_long_ema is None:
            return None

        return ema_rsi_signals(
            previous_short_ema,
            previous_long_ema,
            short_ema,
            long_ema,
            float(self._rsi.value),
            int(self.config.confirmation_rsi),
        )

    def _route(self, side: OrderSide, close: float, *, is_long: bool, is_short: bool) -> None:
        """Enter when flat; for an opposite side close reduce-only first and defer the entry."""
        if self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _guard(self, bar: Bar) -> tuple[bool, bool, bool]:
        """Run the stop/latch path. Returns (blocked, is_long, is_short)."""
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return True, is_long, is_short
            return False, False, False
        return False, is_long, is_short

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_percent),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._short_ema.reset()
        self._long_ema.reset()
        self._rsi.reset()
        self._previous_short_ema = None
        self._previous_long_ema = None
        self._exit_pending = False
        self._deferred_entry = None
