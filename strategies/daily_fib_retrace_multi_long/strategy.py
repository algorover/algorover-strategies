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


class DailyFibRetraceMultiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_type: BarType | None = None
    session_start_hour: int = 9
    session_start_minute: int = 15
    session_end_hour: int = 9
    session_end_minute: int = 30
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.31
    warmup_days: PositiveInt = 90


class DailyFibRetraceMultiLong(Strategy):
    """Prior-day Fibonacci retracement open filters with fib stop long entries.

    FMZ index 3442 (Multi-Condition-Trend-Following-Quantitative-Trading-Strategy-Based-on-Fibonacci-Retracement-Levels.md).
    Executable Pine pulls previous daily high/low via ``request.security(..., "D", ...)`` on a
    1h chart; three long-only open/time branches set fib stop exits. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL`` with ``1-DAY`` context feed. Session window uses UTC 09:15–09:30.
    Review 2026-08-14: Pine ``strategy.entry(..., stop=)`` is a buy-stop trigger, not a market
    open fill when the open filter passes; enter only after ``high >= stop_price``.
    """

    def __init__(self, config: DailyFibRetraceMultiLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        if config.daily_bar_type is not None:
            self.daily_bar_type = config.daily_bar_type
        else:
            symbol = config.instrument_id.symbol.value
            venue = config.instrument_id.venue.value
            self.daily_bar_type = BarType.from_str(f"{symbol}.{venue}-1-DAY-LAST-EXTERNAL")
        self._prev_day_high: float | None = None
        self._prev_day_low: float | None = None
        self._last_daily_high: float | None = None
        self._last_daily_low: float | None = None
        self._exit_pending = False
        self._stop_price = 0.0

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
        if isinstance(data, Bar):
            if data.bar_type == self.daily_bar_type:
                self._ingest_daily(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._ingest_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            if self._exit_pending or (self._stop_price > 0.0 and bar.low.as_double() <= self._stop_price):
                self._exit_pending = True
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._exit_pending = False
        signal = self._advance(bar, trade=True)
        if signal is None:
            return
        enter_long, stop_price, _ = signal
        if enter_long and stop_price > 0.0 and bar.high.as_double() >= stop_price:
            if self._enter(OrderSide.BUY, bar.close.as_double()):
                self._stop_price = stop_price

    def _ingest_daily(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._last_daily_high is not None and self._last_daily_low is not None:
            self._prev_day_high = self._last_daily_high
            self._prev_day_low = self._last_daily_low
        self._last_daily_high = high
        self._last_daily_low = low

    def _fib_levels(self) -> dict[str, float] | None:
        if self._prev_day_high is None or self._prev_day_low is None:
            return None
        prev_high = self._prev_day_high
        prev_low = self._prev_day_low
        span = prev_high - prev_low
        return {
            "fib0": prev_high,
            "fib236": prev_high - span * 0.236,
            "fib382": prev_high - span * 0.382,
            "fib50": prev_high - span * 0.5,
            "fib618": prev_high - span * 0.618,
            "fib1": prev_high - span * 1.0,
        }

    def _in_session(self, ts_ns: int) -> bool:
        dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
        start_minutes = self.config.session_start_hour * 60 + self.config.session_start_minute
        end_minutes = self.config.session_end_hour * 60 + self.config.session_end_minute
        bar_minutes = dt.hour * 60 + dt.minute
        return start_minutes <= bar_minutes <= end_minutes

    def _near(self, a: float, b: float) -> bool:
        if self.instrument is None:
            tick = 0.01
        else:
            tick = float(self.instrument.price_increment)
        return abs(a - b) <= tick * 0.51

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, float, float] | None:
        levels = self._fib_levels()
        if levels is None:
            return None

        open_px = bar.open.as_double()
        low = bar.low.as_double()
        fib236 = levels["fib236"]
        fib50 = levels["fib50"]
        fib618 = levels["fib618"]
        fib382 = levels["fib382"]
        fib1 = levels["fib1"]
        prev_low = self._prev_day_low
        assert prev_low is not None

        buy1 = fib236 <= open_px <= fib50
        buy2 = self._near(open_px, fib618) and self._in_session(bar.ts_event)
        buy3 = open_px < fib236 and open_px < prev_low

        if not trade or not (buy1 or buy2 or buy3):
            return None

        if buy1:
            stop = fib618
        elif buy2:
            stop = fib618 - (fib618 - fib1) / 2.0
        else:
            stop = fib382
        return True, stop, low

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

        return quantity is not None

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
                strategy_slug="daily-fib-retrace-multi-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-fib-retrace-multi-long", instrument_id=str(self.config.instrument_id),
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
        self._last_daily_high = None
        self._last_daily_low = None
        self._exit_pending = False
        self._stop_price = 0.0
