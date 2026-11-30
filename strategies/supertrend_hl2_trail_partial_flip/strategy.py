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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-hl2-trail-partial-flip"


class _ClassicHl2SuperTrend:
    """Pine hl2 SuperTrend with direction flips (FMZ 5361)."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[bool, bool]:
        hl2 = (high + low) / 2.0
        up = hl2 - self.multiplier * atr
        down = hl2 + self.multiplier * atr
        if self.trend_up is None or self.trend_down is None:
            prior_up, prior_down, prior_trend = up, down, self.trend
            self.trend_up, self.trend_down = up, down
        else:
            prior_up, prior_down, prior_trend = self.trend_up, self.trend_down, self.trend
            prev_close = self.prev_close if self.prev_close is not None else close
            self.trend_up = max(up, prior_up) if prev_close > prior_up else up
            self.trend_down = min(down, prior_down) if prev_close < prior_down else down
        if close > prior_down:
            self.trend = 1
        elif close < prior_up:
            self.trend = -1
        self.prev_close = close
        long_flip = self.trend == 1 and prior_trend == -1
        short_flip = self.trend == -1 and prior_trend == 1
        return long_flip, short_flip

    def reset(self) -> None:
        self.trend_up = self.trend_down = self.prev_close = None
        self.trend = 1


class SupertrendHl2TrailPartialFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 59
    atr_multiplier: PositiveFloat = 4.5
    trailing_stop_pct: PositiveFloat = 15.0
    tp1_pct: PositiveFloat = 0.05
    tp1_fraction: PositiveFloat = 0.10
    tp1_enabled: bool = True
    tp2_pct: PositiveFloat = 0.10
    tp2_fraction: PositiveFloat = 0.15
    tp2_enabled: bool = True
    tp3_pct: PositiveFloat = 0.15
    tp3_fraction: PositiveFloat = 0.20
    tp3_enabled: bool = True
    use_trailing_stop: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendHl2TrailPartialFlip(Strategy):
    """hl2 SuperTrend flip with trailing percent stop and partial TP1.

    FMZ index 5361 (Super-Trend-Tracking-Stop-Loss-Strategy.md). Entries on
    ``trend == 1 and trend[1] == -1`` / bearish mirror; initial stop 15% from
    entry ratchets when unrealized gain exceeds 1%; TP1/2/3 partials at 5/10/15%
    for 10/15/20% of entry qty. Pine date window omitted. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``; Pine ``ta.atr`` Wilder seed.
    2026-08-21 review: hl2 trend uses ``close > trend_down[1]`` precedence;
    stop hit on ``close`` (not wick); skip SL when flip signal same bar.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The initial ``trailing_stop_pct`` stop is always the loss exit
    (``use_trailing_stop`` only controls the ratchet); a stop hit cancels open orders
    and closes reduce-only, latched until flat with nothing pending. Partial take-profits
    stay reduce-only fractions of the entry quantity. After a restart an open position
    without stop state gets its stop rebuilt from the actual average fill.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    always-on initial stop, exit latch and restart stop rebuild.
    """

    def __init__(self, config: SupertrendHl2TrailPartialFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.trailing_stop_pct < 100.0:
            raise ValueError("trailing_stop_pct must be at least 0.1 and below 100")
        for fraction in (config.tp1_fraction, config.tp2_fraction, config.tp3_fraction):
            if fraction > 1.0:
                raise ValueError("take-profit fractions must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._supertrend = _ClassicHl2SuperTrend(float(config.atr_multiplier))
        self._entry_price = 0.0
        self._updated_anchor = 0.0
        self._sl_pct = 0.0
        self._stop_price = 0.0
        self._entry_qty = 0.0
        self._tp1_done = False
        self._tp2_done = False
        self._tp3_done = False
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        long_flip, short_flip = self._advance(bar, trade=False)
        stop_hit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0 and not self._rebuild_trade_state(is_long):
                # Open position without a strategy record: exit rather than hold unprotected.
                stop_hit = True
            else:
                stop_hit = self._manage_open(
                    high=high,
                    low=low,
                    close=close,
                    is_long=is_long,
                    skip_stop=long_flip or short_flip,
                )
        if self._exit_pending or stop_hit:
            self._reset_trade_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if long_flip:
            entry = (OrderSide.BUY, close)
            opposite = is_short
        elif short_flip:
            entry = (OrderSide.SELL, close)
            opposite = is_long
        else:
            return
        if opposite:
            # Close the opposite position first; open only once actually flat.
            self._reset_trade_state()
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _rebuild_trade_state(self, is_long: bool) -> bool:
        """Rebuild the initial stop from the actual average fill after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        trail = float(self.config.trailing_stop_pct)
        self._entry_price = entry
        self._updated_anchor = entry
        self._entry_qty = float(positions[0].quantity)
        # Partial take-profit history is unknown after a restart; do not repeat them.
        self._tp1_done = self._tp2_done = self._tp3_done = True
        self._sl_pct = -trail if is_long else trail
        self._stop_price = entry + entry * self._sl_pct / 100.0
        return True

    def _open(self, side: OrderSide, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self._entry_price = close
        self._updated_anchor = close
        self._entry_qty = quantity.as_double()
        self._tp1_done = False
        self._tp2_done = False
        self._tp3_done = False
        trail = float(self.config.trailing_stop_pct)
        self._sl_pct = -trail if side == OrderSide.BUY else trail
        self._stop_price = close + close * self._sl_pct / 100.0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _manage_open(
        self,
        *,
        high: float,
        low: float,
        close: float,
        is_long: bool,
        skip_stop: bool = False,
    ) -> bool:
        if self._stop_price <= 0.0:
            return False
        if is_long:
            if not skip_stop and close <= self._stop_price:
                return True
            if (
                self.config.tp1_enabled
                and not self._tp1_done
                and high >= self._entry_price * (1.0 + self.config.tp1_pct)
            ):
                self._partial_close(self.config.tp1_fraction)
                self._tp1_done = True
            if (
                self.config.tp2_enabled
                and not self._tp2_done
                and high >= self._entry_price * (1.0 + self.config.tp2_pct)
            ):
                self._partial_close(self.config.tp2_fraction)
                self._tp2_done = True
            if (
                self.config.tp3_enabled
                and not self._tp3_done
                and high >= self._entry_price * (1.0 + self.config.tp3_pct)
            ):
                self._partial_close(self.config.tp3_fraction)
                self._tp3_done = True
            if self.config.use_trailing_stop:
                strategy_pct = (close - self._updated_anchor) / self._updated_anchor * 100.0
                if strategy_pct > 1.0:
                    self._sl_pct += strategy_pct - 1.0
                    new_sl = self._updated_anchor + self._updated_anchor * self._sl_pct / 100.0
                    self._stop_price = max(self._stop_price, new_sl)
                    self._updated_anchor = self._stop_price
        else:
            if not skip_stop and close >= self._stop_price:
                return True
            if (
                self.config.tp1_enabled
                and not self._tp1_done
                and low <= self._entry_price * (1.0 - self.config.tp1_pct)
            ):
                self._partial_close(self.config.tp1_fraction)
                self._tp1_done = True
            if (
                self.config.tp2_enabled
                and not self._tp2_done
                and low <= self._entry_price * (1.0 - self.config.tp2_pct)
            ):
                self._partial_close(self.config.tp2_fraction)
                self._tp2_done = True
            if (
                self.config.tp3_enabled
                and not self._tp3_done
                and low <= self._entry_price * (1.0 - self.config.tp3_pct)
            ):
                self._partial_close(self.config.tp3_fraction)
                self._tp3_done = True
            if self.config.use_trailing_stop:
                strategy_pct = (close - self._updated_anchor) / self._updated_anchor * 100.0
                if strategy_pct < -1.0:
                    self._sl_pct += strategy_pct + 1.0
                    new_sl = self._updated_anchor + self._updated_anchor * self._sl_pct / 100.0
                    self._stop_price = min(self._stop_price, new_sl)
                    self._updated_anchor = self._stop_price
        return False

    def _partial_close(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        qty = self._entry_qty * float(fraction)
        partial = self.instrument.make_qty(qty, round_down=True)
        if partial.as_double() <= 0.0:
            return
        side = OrderSide.SELL if positions[0].is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=partial,
                reduce_only=True,
            ),
        )

    def _reset_trade_state(self) -> None:
        self._entry_price = 0.0
        self._updated_anchor = 0.0
        self._sl_pct = 0.0
        self._stop_price = 0.0
        self._entry_qty = 0.0
        self._tp1_done = False
        self._tp2_done = False
        self._tp3_done = False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            return False, False
        return self._supertrend.update(high, low, close, float(self._atr.value))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _qty(self, price: float):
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._supertrend.reset()
        self._reset_trade_state()
        self._exit_pending = False
        self._deferred_entry = None
