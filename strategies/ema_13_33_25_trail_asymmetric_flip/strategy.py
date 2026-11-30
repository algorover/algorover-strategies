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


STRATEGY_SLUG = "ema-13-33-25-trail-asymmetric-flip"


class Ema133325TrailAsymmetricFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 13
    mid_ema_length: PositiveInt = 25
    long_ema_length: PositiveInt = 33
    trail_distance_pct: PositiveFloat = 0.4
    trail_offset_pct: PositiveFloat = 0.08
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema133325TrailAsymmetricFlip(Strategy):
    """EMA stance flip with asymmetric exits and bar-high/low trailing stop.

    FMZ index 5699 (Advanced-Trend-Capture-EMA-Crossover-Strategy-with-Dynamic-Trailing-Stop.md).
    Long when EMA(13) >= EMA(33); short when EMA(13) <= EMA(33). Exit long when EMA(13) < EMA(33);
    exit short when EMA(13) > EMA(25). While open, trail from bar high/low minus Pine trail points
    converted to ``trail_distance_pct`` / ``trail_offset_pct``. One exit action per bar (Pine
    ``isExiting``). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; Pine 10/2 point trail → pct.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A stance flip closes the open position reduce-only first
    and defers the new entry (with its signal-bar trail anchor) until
    ``on_position_closed`` proves the account flat with no pending orders. The ratcheting
    trail is armed from the entry bar extreme, never loosens, and is the loss exit; a
    trail hit cancels open orders and latches reduce-only closing until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    trail exit latch.
    """

    def __init__(self, config: Ema133325TrailAsymmetricFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.trail_distance_pct < 100:
            raise ValueError("trail_distance_pct must be at least 0.01 and below 100")
        if not 0.001 <= config.trail_offset_pct < 100:
            raise ValueError("trail_offset_pct must be at least 0.001 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short = ExponentialMovingAverage(int(config.short_ema_length))
        self._mid = ExponentialMovingAverage(int(config.mid_ema_length))
        self._long = ExponentialMovingAverage(int(config.long_ema_length))
        self._trail_stop = 0.0
        self._bar_exiting = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        self._bar_exiting = False
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        trail_hit = False
        if in_position and not self._exit_pending:
            self._refresh_trail(high=high, low=low, is_long=is_long)
            trail_hit = (is_long and low <= self._trail_stop) or (
                is_short and high >= self._trail_stop
            )
        emas = self._advance(bar, trade=True)
        if self._exit_pending or trail_hit:
            if trail_hit:
                # Source: one exit action per bar; no entry on the exit bar.
                self._trail_stop = 0.0
                self._bar_exiting = True
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if emas is None or self._has_pending():
            return
        short_ema, mid_ema, long_ema = emas
        side = None
        if not self._bar_exiting and short_ema >= long_ema and not is_long:
            side = OrderSide.BUY
        elif not self._bar_exiting and short_ema <= long_ema and not is_short:
            side = OrderSide.SELL
        if side is not None:
            if in_position:
                # Close the opposite position first; open only once actually flat.
                self._close_position(trade_id)
                self._deferred_entry = (side, close, high, low)
                return
            self._enter(side, close, high, low)
            return
        if not self._bar_exiting and is_long and short_ema < long_ema:
            self._close_position(trade_id)
        elif not self._bar_exiting and is_short and short_ema > mid_ema:
            self._close_position(trade_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self._short.update_raw(close)
        self._mid.update_raw(close)
        self._long.update_raw(close)
        if not self._short.initialized or not self._mid.initialized or not self._long.initialized:
            return None
        if not trade:
            return None
        return float(self._short.value), float(self._mid.value), float(self._long.value)

    def _arm_trail(self, *, entry: float, high: float, low: float, is_long: bool) -> None:
        trail_frac = float(self.config.trail_distance_pct) / 100.0
        offset_frac = float(self.config.trail_offset_pct) / 100.0
        if is_long:
            anchor = high * (1.0 - trail_frac)
            self._trail_stop = anchor * (1.0 - offset_frac)
        else:
            anchor = low * (1.0 + trail_frac)
            self._trail_stop = anchor * (1.0 + offset_frac)
        _ = entry

    def _refresh_trail(self, *, high: float, low: float, is_long: bool) -> None:
        trail_frac = float(self.config.trail_distance_pct) / 100.0
        offset_frac = float(self.config.trail_offset_pct) / 100.0
        if is_long:
            anchor = high * (1.0 - trail_frac)
            candidate = anchor * (1.0 - offset_frac)
            self._trail_stop = max(self._trail_stop, candidate) if self._trail_stop > 0.0 else candidate
        else:
            anchor = low * (1.0 + trail_frac)
            candidate = anchor * (1.0 + offset_frac)
            self._trail_stop = min(self._trail_stop, candidate) if self._trail_stop > 0.0 else candidate

    def _close_position(self, trade_id: InstrumentId) -> None:
        self.close_all_positions(trade_id, reduce_only=True)
        self._trail_stop = 0.0
        self._bar_exiting = True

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, high, low = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, high, low)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, high: float, low: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self._arm_trail(entry=price, high=high, low=low, is_long=side == OrderSide.BUY)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._short.reset()
        self._mid.reset()
        self._long.reset()
        self._trail_stop = 0.0
        self._bar_exiting = False
