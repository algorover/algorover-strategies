from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _bar_utc_date(bar: Bar) -> date:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


STRATEGY_SLUG = "session-third-bar-breakout"


class SessionThirdBarBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    opening_bars: PositiveInt = 3
    target_pct: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 5.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SessionThirdBarBreakout(Strategy):
    """Daily opening-range breakout after the Nth session bar.

    FMZ index 2977 — Intraday-Breakout-Strategy-Based-on-3-Minute-Candle-High-Low-Points.md.
    Pine records the third bar high/low, locks a base when close clears the range, then
    trades breakouts with a fixed point target and session-end flat. Banknifty session
    times and 100-point targets become UTC daily sessions, 1-hour bars (first three
    hourly bars as opening range), and percent targets for crypto perps. Pine lacks
    a daily reset on ``isCandleFound``; this port resets each UTC day.

    Changelog:
    - 2026-08-12: Pine checks ``opentrades == 0`` before exits; skip same-bar re-entry
      after take-profit flatten.
    - 2026-09-26: Strategy Refactor V3. Opening orders go only through the shared managed
      capital-fraction decision with the Runtime exposure snapshot; entries only when flat.
      The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
      bar's high/low breaches the percentage from the actual average entry price (rebuilt
      from the cache after a restart), then latches (cancel open orders, keep closing)
      until flat with nothing pending.
    """

    def __init__(self, config: SessionThirdBarBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._bar_count = 0
        self._third_high: float | None = None
        self._third_low: float | None = None
        self._range_ready = False
        self._base_high: float | None = None
        self._base_low: float | None = None
        self._target_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._sync_session(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._sync_session(bar)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        flat = not is_long and not is_short
        if is_long and self._target_price > 0.0 and high >= self._target_price:
            self._flatten()
        elif is_short and self._target_price > 0.0 and low <= self._target_price:
            self._flatten()
        if self._range_ready and self._third_high is not None and self._third_low is not None:
            if self._base_high is None and close > self._third_high:
                self._base_high = close
                self._base_low = low
        if flat and self._base_high is not None and self._base_low is not None:
            if self.config.allow_long and high > self._base_high:
                entry = high
                self._enter(OrderSide.BUY, entry)
                self._target_price = entry * (1.0 + float(self.config.target_pct) / 100.0)
            elif self.config.allow_short and low < self._base_low:
                entry = low
                self._enter(OrderSide.SELL, entry)
                self._target_price = entry * (1.0 - float(self.config.target_pct) / 100.0)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._target_price = 0.0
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _sync_session(self, bar: Bar) -> None:
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            if self._session_date is not None:
                self._flatten()
            self._session_date = bar_date
            self._bar_count = 0
            self._third_high = None
            self._third_low = None
            self._range_ready = False
            self._base_high = None
            self._base_low = None
            self._target_price = 0.0
        self._bar_count += 1
        if not self._range_ready and self._bar_count == int(self.config.opening_bars):
            self._third_high = bar.high.as_double()
            self._third_low = bar.low.as_double()
            self._range_ready = True

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._target_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._session_date = None
        self._bar_count = 0
        self._third_high = None
        self._third_low = None
        self._range_ready = False
        self._base_high = None
        self._base_low = None
        self._target_price = 0.0
        self._exit_pending = False
