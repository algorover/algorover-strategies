from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-stack-trail-stance-flip"


class EmaStackTrailStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 3
    ema_mid_length: PositiveInt = 7
    ema_slow_length: PositiveInt = 13
    trail_arm_pct: PositiveFloat = 5.0
    trail_offset_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStackTrailStanceFlip(Strategy):
    """Three-EMA bullish/bearish stack stance with percent trailing stop.

    FMZ index 4993 (Polygon-Moving-Average-Strategy.md). Long while
    ``close > ema3 > ema7 > ema13``; short on the inverse stack. Pine trailing
    stop uses ``close * 0.05`` arm and ``close * 0.02`` offset (5% / 2%). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: review — trail stop ratchets from bar high/low extreme
    after arm, matching Pine ``strategy.exit`` trailing semantics.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot. An
    opposite stance closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (the source trail only protects after the 5%
    arm) and the trailing stop both close reduce-only through an exit latch (cancel
    open orders, keep closing until flat). After a restart the trail reference is
    rebuilt from the actual average entry price; a net position without a strategy
    position record is closed.
    """

    def __init__(self, config: EmaStackTrailStanceFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_mid_length:
            raise ValueError("ema_fast_length must be less than ema_mid_length")
        if config.ema_mid_length >= config.ema_slow_length:
            raise ValueError("ema_mid_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.trail_offset_pct >= 100:
            raise ValueError("trail_offset_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema1 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema2 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema3 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._entry_ref = 0.0
        self._extreme = 0.0
        self._trail_stop = 0.0
        self._trail_armed = False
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

    def _signals(self, bar: Bar) -> int | None:
        return self._advance(bar, trade=True)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        stance = self._signals(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._stop_hit(high, low, is_long=is_long)
            or self._trail_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if stance is None or self._has_pending():
            return
        if stance == 1:
            side = OrderSide.BUY
        elif stance == -1:
            side = OrderSide.SELL
        else:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._clear_trail()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _trail_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent trailing stop: arms at trail_arm_pct, trails by trail_offset_pct."""
        arm_frac = float(self.config.trail_arm_pct) / 100.0
        offset_frac = float(self.config.trail_offset_pct) / 100.0
        if self._entry_ref <= 0.0:
            # Restart without trail state: rebuild the reference from the actual fill.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                return False
            self._entry_ref = entry
            self._extreme = entry
            self._trail_stop = entry * (1.0 - offset_frac if is_long else 1.0 + offset_frac)
            self._trail_armed = False
        if is_long:
            self._extreme = max(self._extreme, high)
            if (
                not self._trail_armed
                and (self._extreme - self._entry_ref) / self._entry_ref >= arm_frac
            ):
                self._trail_armed = True
            if self._trail_armed:
                self._trail_stop = max(self._trail_stop, self._extreme * (1.0 - offset_frac))
            return self._trail_armed and low <= self._trail_stop
        self._extreme = min(self._extreme, low) if self._extreme else low
        if (
            not self._trail_armed
            and (self._entry_ref - self._extreme) / self._entry_ref >= arm_frac
        ):
            self._trail_armed = True
        if self._trail_armed:
            candidate = self._extreme * (1.0 + offset_frac)
            self._trail_stop = min(self._trail_stop, candidate) if self._trail_stop else candidate
        return self._trail_armed and high >= self._trail_stop

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_trail()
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        self._ema1.update_raw(close)
        self._ema2.update_raw(close)
        self._ema3.update_raw(close)
        if not (
            self._ema1.initialized
            and self._ema2.initialized
            and self._ema3.initialized
        ):
            return None
        e1 = float(self._ema1.value)
        e2 = float(self._ema2.value)
        e3 = float(self._ema3.value)
        if not trade:
            return 0
        if close > e1 and e1 > e2 and e2 > e3:
            return 1
        if close < e1 and e1 < e2 and e2 < e3:
            return -1
        return None

    def _clear_trail(self) -> None:
        self._entry_ref = 0.0
        self._extreme = 0.0
        self._trail_stop = 0.0
        self._trail_armed = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        offset_frac = float(self.config.trail_offset_pct) / 100.0
        self._entry_ref = price
        self._extreme = price
        self._trail_stop = price * (1.0 - offset_frac if side == OrderSide.BUY else 1.0 + offset_frac)
        self._trail_armed = False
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()
        self._ema3.reset()
        self._clear_trail()
        self._exit_pending = False
        self._deferred_entry = None
