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


STRATEGY_SLUG = "vwap-ema-streak-trend"


class VwapEmaStreakTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 200
    long_take_profit_pct: PositiveFloat = 3.5
    long_stop_loss_pct: PositiveFloat = 1.4
    short_take_profit_pct: PositiveFloat = 2.5
    short_stop_loss_pct: PositiveFloat = 0.9
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapEmaStreakTrend(Strategy):
    """Cumulative VWAP and EMA streak trend follower with percent brackets.

    Pine uses ``price = close[1]``, cumulative ``vwap(price)``, and ``ema(price, 200)``.
    Entries require three consecutive bars with price above/below both VWAP and EMA.
    Bracket take-profit and stop-loss levels follow Pine percent-of-entry rules. Date-window
    inputs are omitted.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A reversal, or an
    entry on the bar of a take-profit exit, closes reduce-only first and opens in
    ``on_position_closed`` once the account is flat with nothing pending. A stop-loss
    breach cancels open orders and latches reduce-only closes until flat with nothing
    pending (no entry on that bar). After a restart without bracket state the levels are
    rebuilt from the actual average entry.

    Changelog:
    - 2026-08-12: Fix brackets — only set TP/SL on new entry/flip; Pine keeps
      ``strategy.position_avg_price`` levels and must not refresh off later signal closes.
    """

    def __init__(self, config: VwapEmaStreakTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.01 <= pct <= 99.99:
                raise ValueError("stop-loss percents must be between 0.01 and 99.99")
        if config.short_take_profit_pct >= 100.0:
            raise ValueError("short_take_profit_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(config.ema_period)
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._prev_close: float | None = None
        self._a_long_hist: list[bool] = []
        self._a_short_hist: list[bool] = []
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_long, entry_short = self._advance(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_price <= 0.0:
            # Restart without bracket state: rebuild the levels from the actual average fill.
            entry = self._entry_price()
            if entry is not None:
                self._set_brackets(entry, long=is_long)
        if self._exit_pending or (in_position and self._stop_price <= 0.0):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        closing = False
        if in_position:
            if is_long:
                stop_hit = low <= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            else:
                stop_hit = high >= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
            if stop_hit:
                self._stop_price = self._take_profit_price = 0.0
                self._latch_exit(True)
                return
            if tp_hit:
                self._stop_price = self._take_profit_price = 0.0
                closing = True

        side = None
        if entry_long:
            if not is_long:
                side = OrderSide.BUY
        elif entry_short:
            if not is_short:
                side = OrderSide.SELL
        if in_position and (closing or side is not None):
            # Close reduce-only first; the new position opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._open(side, close)

    def _set_brackets(self, price: float, *, long: bool) -> None:
        if long:
            self._stop_price = price * (1.0 - float(self.config.long_stop_loss_pct) / 100.0)
            self._take_profit_price = price * (1.0 + float(self.config.long_take_profit_pct) / 100.0)
        else:
            self._stop_price = price * (1.0 + float(self.config.short_stop_loss_pct) / 100.0)
            self._take_profit_price = price * (1.0 - float(self.config.short_take_profit_pct) / 100.0)

    def _open(self, side: OrderSide, price: float) -> None:
        self._set_brackets(price, long=side == OrderSide.BUY)
        self._enter(side, price)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        entry_long = entry_short = False
        if self._prev_close is not None:
            price = self._prev_close
            self._cum_pv += price * volume
            self._cum_vol += volume
            vprice = self._cum_pv / self._cum_vol if self._cum_vol > 0.0 else price
            self._ema.update_raw(price)
            if self._ema.initialized:
                trend = self._ema.value
                a_long = price > trend and price > vprice
                a_short = price < trend and price < vprice
                self._a_long_hist.append(a_long)
                self._a_short_hist.append(a_short)
                if len(self._a_long_hist) >= 3:
                    entry_long = self._a_long_hist[-1] and self._a_long_hist[-2] and self._a_long_hist[-3]
                if len(self._a_short_hist) >= 3:
                    entry_short = self._a_short_hist[-1] and self._a_short_hist[-2] and self._a_short_hist[-3]
        self._prev_close = close
        return entry_long, entry_short

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._ema.reset()
        self._cum_pv = self._cum_vol = 0.0
        self._prev_close = None
        self._a_long_hist.clear()
        self._a_short_hist.clear()
        self._stop_price = self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
