from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DailyPivotPpBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    trade_level: str = "PP"
    allow_long: bool = True
    allow_short: bool = False
    max_loss_factor: PositiveFloat = 0.5
    entry_max_hour_utc: PositiveInt = 8
    session_close_hour_utc: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.31
    warmup_days: PositiveInt = 45


class DailyPivotPpBreakoutLong(Strategy):
    """Daily pivot-point intraday breakout long with session flat.

    FMZ index 4702 (Intraday-Pivot-Points-Trading-Strategy.md). Computes PP/R1/S1
    and PDH/PDL from prior completed day; long when ``open < level < close`` with
    ``hour < 13`` (mapped to ``entry_max_hour_utc`` for crypto UTC bars); stop
    distance from ``prev_close * maxLoss`` (Pine ``orbPrevDayClose*maxLoss``, not
    percent); ``strategy.close_all`` at session end.
    Default long-only on PP. Source chart ``period: 1d`` with intraday session →
  ``1-HOUR-LAST-EXTERNAL`` plus native daily bars for pivots. Indian 09:15–15:30
    session approximated as UTC hours ``<8`` entry / ``>=10`` flat.

    Changelog 2026-08-19: initial port; IST session mapped to UTC hours.
    Changelog 2026-08-19: stop distance uses Pine ``prev_close * maxLoss`` factor.
    """

    def __init__(self, config: DailyPivotPpBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.max_loss_factor < 1:
            raise ValueError("max_loss_factor must be at least 0.001 and below 1")
        if config.trade_level not in {"PP", "PDH", "PDL", "R1", "S1"}:
            raise ValueError("trade_level must be PP, PDH, PDL, R1, or S1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._prev_day_high: float | None = None
        self._prev_day_low: float | None = None
        self._prev_day_close: float | None = None
        self._last_day_high: float | None = None
        self._last_day_low: float | None = None
        self._last_day_close: float | None = None
        self._stop_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._on_daily(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._on_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._advance(bar, trade=True)

    def _on_daily(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._last_day_high is not None:
            self._prev_day_high = self._last_day_high
            self._prev_day_low = self._last_day_low
            self._prev_day_close = self._last_day_close
        self._last_day_high = high
        self._last_day_low = low
        self._last_day_close = close

    def _trade_level(self) -> float | None:
        if (
            self._prev_day_high is None
            or self._prev_day_low is None
            or self._prev_day_close is None
        ):
            return None
        pp = (self._prev_day_high + self._prev_day_low + self._prev_day_close) / 3.0
        r1 = 2.0 * pp - self._prev_day_low
        s1 = 2.0 * pp - self._prev_day_high
        level = self.config.trade_level
        if level == "PDH":
            return self._prev_day_high
        if level == "PDL":
            return self._prev_day_low
        if level == "R1":
            return r1
        if level == "S1":
            return s1
        return pp

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        level = self._trade_level()
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        hour = ts.hour

        if not trade:
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        stop_hit = self._stop_price > 0.0 and (
            (is_long and low <= self._stop_price) or (is_short and high >= self._stop_price)
        )
        if (is_long or is_short) and (
            self._exit_pending or stop_hit or self._stop_price <= 0.0
            or hour >= int(self.config.session_close_hour_utc)
        ):
            self._exit_pending = True
            self.cancel_all_orders(trade_id)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending() or level is None or hour >= int(self.config.entry_max_hour_utc):
            return
        long_sig = bool(self.config.allow_long) and open_px < level < close
        short_sig = bool(self.config.allow_short) and open_px > level > close
        if is_long or is_short:
            if (is_long and short_sig) or (is_short and long_sig):
                self._exit_pending = True
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._exit_pending = False
        self._stop_price = 0.0
        if long_sig:
            self._enter(OrderSide.BUY, close)
        elif short_sig:
            self._enter(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        if self._prev_day_close is None:
            return
        distance = self._prev_day_close * float(self.config.max_loss_factor)
        stop = price - distance if side == OrderSide.BUY else price + distance
        if distance <= 0.0 or stop <= 0.0:
            return
        quantity = self._qty(price)
        if quantity is not None:
            self._stop_price = stop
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
                strategy_slug="daily-pivot-pp-breakout-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-pivot-pp-breakout-long", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._prev_day_high = None
        self._prev_day_low = None
        self._prev_day_close = None
        self._last_day_high = None
        self._last_day_low = None
        self._last_day_close = None
        self._stop_price = 0.0
        self._exit_pending = False
