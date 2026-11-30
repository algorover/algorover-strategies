from __future__ import annotations

from collections import deque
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


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class DailyCloseOpenSma200FlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    sma_length: PositiveInt = 200
    close_hour: PositiveInt = 20
    close_minute: int = 0
    open_hour: PositiveInt = 9
    open_minute: PositiveInt = 30
    bar_interval_minutes: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.33
    max_hold_bars: PositiveInt = 24
    warmup_days: PositiveInt = 250


class DailyCloseOpenSma200Flip(Strategy):
    """Close entry with next-open flat, filtered by daily SMA200.

    FMZ index 4669 (收盘买开盘卖策略Closing-Position-Strategy.md). At session
    close proxy (Pine ``hour==20, minute==0``) enter long when ``daily_close >
    sma200`` else short; at next session open proxy (``09:30``) flatten. Stock
    session times kept as UTC hour/minute on ``1-HOUR-LAST-EXTERNAL`` bars for
    24/7 crypto. Source ``period: 1h`` with daily ``request.security`` →
    ``1-HOUR-LAST-EXTERNAL`` + ``1-DAY-LAST-EXTERNAL``. At session close the
    signal uses the hourly bar close as Pine ``request.security(D, close)``
    proxy; SMA200 is computed on completed daily closes (canonical 200-day SMA,
    not Pine ``ta.sma`` on 200 hourly samples). 2026-08-19 review: close-bar
    filter uses session close, not stale completed daily close.
    """

    def __init__(self, config: DailyCloseOpenSma200FlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        length = int(config.sma_length)
        self._daily_closes: deque[float] = deque(maxlen=length)
        self._latest_daily_close: float | None = None
        self._sma200: float | None = None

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
                self._advance_daily(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance_hourly(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.daily_bar_type:
            self._advance_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._holding_limit_reached():
            return
        self._advance_hourly(bar, trade=True)

    def _advance_daily(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._daily_closes.append(close)
        self._latest_daily_close = close
        length = int(self.config.sma_length)
        if len(self._daily_closes) >= length:
            self._sma200 = sum(self._daily_closes) / length

    def _advance_hourly(self, bar: Bar, *, trade: bool) -> None:
        if self._sma200 is None:
            return
        bar_open = self._bar_open_time(bar)
        minute_of_day = bar_open.hour * 60 + bar_open.minute
        close_minute = int(self.config.close_hour) * 60 + int(self.config.close_minute)
        open_minute = int(self.config.open_hour) * 60 + int(self.config.open_minute)
        is_close_bar = minute_of_day == close_minute
        is_open_bar = (open_minute - minute_of_day) % 1440 < int(self.config.bar_interval_minutes)
        if not trade or (not is_close_bar and not is_open_bar):
            return
        if self._has_pending():
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_open_bar and (is_long or is_short):
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if not is_close_bar:
            return

        session_close = bar.close.as_double()
        sma = self._sma200
        assert sma is not None
        if session_close > sma and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._submit(OrderSide.BUY, bar.close.as_double())
        elif session_close < sma and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._submit(OrderSide.SELL, bar.close.as_double())

    def _bar_open_time(self, bar: Bar) -> datetime:
        event_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        return event_time - timedelta(minutes=int(self.config.bar_interval_minutes))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
                strategy_slug="daily-close-open-sma200-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-close-open-sma200-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._daily_closes.clear()
        self._latest_daily_close = None
        self._sma200 = None
