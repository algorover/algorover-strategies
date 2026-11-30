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


STRATEGY_SLUG = "quadriple-ema"


def crossed_over(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    """Return whether series A moved from at-or-below series B to above it."""
    return previous_a <= previous_b and a > b


def crossed_under(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    """Return whether series A moved from at-or-above series B to below it."""
    return previous_a >= previous_b and a < b


def entry_signals(
    previous_ema55: float,
    previous_ema21: float,
    ema8: float,
    ema13: float,
    ema21: float,
    ema55: float,
) -> tuple[bool, bool, bool]:
    """Return long cross, short cross, and full-stack alignment for the cross."""
    long_cross = crossed_under(previous_ema55, previous_ema21, ema55, ema21)
    short_cross = crossed_over(previous_ema55, previous_ema21, ema55, ema21)
    aligned = (long_cross and ema8 > ema13 > ema21 > ema55) or (
        short_cross and ema8 < ema13 < ema21 < ema55
    )
    return long_cross, short_cross, aligned


class QuadripleEmaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema8_period: PositiveInt = 8
    ema13_period: PositiveInt = 13
    ema21_period: PositiveInt = 21
    ema55_period: PositiveInt = 55
    stop_loss_ticks: PositiveInt = 150
    take_profit_ticks: PositiveInt = 1000
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class QuadripleEmaStrategy(Strategy):
    """Trade every EMA55/EMA21 cross and preserve the source bracket rules.

    The Pine source always reverses on an EMA55/EMA21 cross. Its earlier guarded
    entry blocks only attach a 150-tick stop and 1000-tick target when the strategy
    is flat and all four EMAs are aligned on that same cross. Reversal entries do
    not receive a new bracket. Pine ``loss`` and ``profit`` values are tick counts,
    so bracket distances use the instrument price increment.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A cross against an open position closes
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending. Reversal entries carry no source bracket, so ``stop_loss_pct`` closes any
    position when a completed bar breaches that distance from the actual average entry
    (also after a restart, when bracket state is lost); a net position without a
    strategy position record is closed. Bracket and stop exits latch until flat with
    nothing pending, and no entry is taken on that path.
    """

    def __init__(self, config: QuadripleEmaStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema8 = ExponentialMovingAverage(int(config.ema8_period))
        self._ema13 = ExponentialMovingAverage(int(config.ema13_period))
        self._ema21 = ExponentialMovingAverage(int(config.ema21_period))
        self._ema55 = ExponentialMovingAverage(int(config.ema55_period))
        self._previous_ema21: float | None = None
        self._previous_ema55: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side: OrderSide | None = None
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
        signal = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and (
            self._bracket_hit(bar, is_long=is_long, is_short=is_short)
            or self._risk_exit_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal is None or self._has_pending():
            return

        long_cross, short_cross, aligned = signal
        if not long_cross and not short_cross:
            return

        was_flat = not is_long and not is_short
        close = bar.close.as_double()
        if long_cross:
            if is_short:
                self._clear_bracket()
                self._flip(OrderSide.BUY, close)
                return
            if not is_long:
                self._enter(OrderSide.BUY, close)
            self._set_bracket(OrderSide.BUY, close) if was_flat and aligned else self._clear_bracket()
        elif short_cross:
            if is_long:
                self._clear_bracket()
                self._flip(OrderSide.SELL, close)
                return
            if not is_short:
                self._enter(OrderSide.SELL, close)
            self._set_bracket(OrderSide.SELL, close) if was_flat and aligned else self._clear_bracket()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        close = bar.close.as_double()
        self._ema8.update_raw(close)
        self._ema13.update_raw(close)
        self._ema21.update_raw(close)
        self._ema55.update_raw(close)
        if not all(
            (self._ema8.initialized, self._ema13.initialized, self._ema21.initialized, self._ema55.initialized)
        ):
            return None

        ema21 = float(self._ema21.value)
        ema55 = float(self._ema55.value)
        if self._previous_ema21 is None or self._previous_ema55 is None:
            self._previous_ema21 = ema21
            self._previous_ema55 = ema55
            return None
        signal = entry_signals(
            self._previous_ema55,
            self._previous_ema21,
            float(self._ema8.value),
            float(self._ema13.value),
            ema21,
            ema55,
        )
        self._previous_ema21 = ema21
        self._previous_ema55 = ema55
        return signal if trade else None

    def _set_bracket(self, side: OrderSide, entry_price: float) -> None:
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        stop_distance = int(self.config.stop_loss_ticks) * tick_size
        target_distance = int(self.config.take_profit_ticks) * tick_size
        if side == OrderSide.BUY:
            self._stop_price = entry_price - stop_distance
            self._take_profit_price = entry_price + target_distance
        else:
            self._stop_price = entry_price + stop_distance
            self._take_profit_price = entry_price - target_distance
        self._bracket_side = side

    def _bracket_hit(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._bracket_side == OrderSide.BUY and is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        if self._bracket_side == OrderSide.SELL and is_short:
            return high >= self._stop_price or low <= self._take_profit_price
        return False

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = None



    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat (no bracket)."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._clear_bracket()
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
        quantity = self._quantity(price)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema8 = ExponentialMovingAverage(int(self.config.ema8_period))
        self._ema13 = ExponentialMovingAverage(int(self.config.ema13_period))
        self._ema21 = ExponentialMovingAverage(int(self.config.ema21_period))
        self._ema55 = ExponentialMovingAverage(int(self.config.ema55_period))
        self._previous_ema21 = None
        self._previous_ema55 = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
