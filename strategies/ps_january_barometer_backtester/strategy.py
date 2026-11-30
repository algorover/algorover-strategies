# 原始逻辑作者：PrivacySmurf。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "ps-january-barometer-backtester"


class StockJanuaryHighConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType

    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


_NY = ZoneInfo("America/New_York")


def _observed(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (nth - 1))


def _good_friday(year: int) -> date:
    # 公历复活节的计算，随后回退两天得到交易所假日。
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    weekday = (32 + 2 * e + 2 * i - h - k) % 7
    offset = (a + 11 * h + 22 * weekday) // 451
    month, zero_day = divmod(h + weekday - 7 * offset + 114, 31)
    return date(year, month, zero_day + 1) - timedelta(days=2)


# SPY 上市后已知的全国哀悼、灾害和市场紧急停市。
_SPECIAL_CLOSURES = frozenset({
    date(1994, 4, 27), date(2001, 9, 11), date(2001, 9, 12), date(2001, 9, 13),
    date(2001, 9, 14), date(2004, 6, 11), date(2007, 1, 2), date(2012, 10, 29),
    date(2012, 10, 30), date(2018, 12, 5), date(2025, 1, 9),
})


@lru_cache(maxsize=8)
def _exchange_holidays(year: int) -> frozenset[date]:
    memorial = date(year, 5, 31)
    holidays = {
        _nth_weekday(year, 2, 0, 3), _good_friday(year),
        memorial - timedelta(days=memorial.weekday()),
        _observed(date(year, 7, 4)), _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4), _observed(date(year, 12, 25)),
    }
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:
        holidays.add(_observed(new_year))
    if year >= 1998:
        holidays.add(_nth_weekday(year, 1, 0, 3))
    if year >= 2022:
        holidays.add(_observed(date(year, 6, 19)))
    return frozenset(holidays)


def _sessions(start: date, end: date) -> set[date]:
    """列出区间内应到齐的 NYSE 常规交易日，不以日历天数猜测完整窗口。"""
    sessions: set[date] = set()
    day = start
    while day < end:
        if day.weekday() < 5 and day not in _exchange_holidays(day.year) and day not in _SPECIAL_CLOSURES:
            sessions.add(day)
        day += timedelta(days=1)
    return sessions


class CompletedStockPeriod:
    """日线时标是纽约交易日左边界。到下一周期才消费前一完整周期。"""

    def __init__(self, *, monthly: bool) -> None:
        self._monthly = monthly
        self._start: date | None = None
        self._dates: set[date] = set()
        self._close = 0.0
        self._high = 0.0

    def update(self, timestamp: int, high: float, close: float) -> tuple[date, float, float] | None:
        day = datetime.fromtimestamp(timestamp // 1_000_000_000, tz=_NY).date()
        start = day.replace(day=1) if self._monthly else day - timedelta(days=day.weekday())
        complete = None
        if self._start is not None and start != self._start:
            if self._monthly:
                end = date(self._start.year + (self._start.month == 12), self._start.month % 12 + 1, 1)
            else:
                end = self._start + timedelta(days=7)
            if start == end and self._dates == _sessions(self._start, end):
                complete = self._start, self._high, self._close
            self._dates.clear()
            self._high = 0.0
        self._start = start
        self._dates.add(day)
        self._close = close
        self._high = max(self._high, high)
        return complete

class JanuaryHighSignal:
    """仅用确认的一月最高点，二至六月突破才开多，十二月结束后平仓。"""

    def __init__(self) -> None:
        self._period = CompletedStockPeriod(monthly=True)
        self._previous: date | None = None
        self._january_high: float | None = None
        self._initiated = False

    def update(self, timestamp: int, high: float, close: float) -> tuple[bool, bool, float | None]:
        confirmed = self._period.update(timestamp, high, close)
        if confirmed is None:
            return False, False, None
        month, confirmed_high, confirmed_close = confirmed
        previous, self._previous = self._previous, month
        contiguous = previous is not None and (month.year * 12 + month.month) - (previous.year * 12 + previous.month) == 1
        if not contiguous:
            self._january_high = None
            self._initiated = False
        if month.month == 1 and contiguous:
            self._january_high = confirmed_high
            self._initiated = False
        if 2 <= month.month <= 6 and self._january_high is not None and confirmed_close > self._january_high:
            self._initiated = True
        if month.month == 12:
            self._initiated = False
            return False, True, confirmed_close
        return self._initiated, False, confirmed_close


class StockJanuaryHigh(Strategy):
    def __init__(self, config: StockJanuaryHighConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.bar_type.spec.timedelta.value != 86_400_000_000_000 or config.instrument_id.venue.value != "ALPACA":
            raise ValueError("NYSE month aggregation requires an Alpaca daily bar")
        super().__init__(config)
        self.instrument = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        if bar.bar_type != self.config.bar_type or bar.ts_event <= self._last_bar_ns:
            return
        price = float(bar.close)
        if not isfinite(price) or price <= 0:
            return
        self._last_bar_ns = bar.ts_event
        enter, exit_signal, previous_month_close = self._signal.update(bar.ts_event, float(bar.high), price)
        risk_price = self._known_close
        self._known_close = price
        if risk_price is None:
            return
        price = previous_month_close if previous_month_close is not None else risk_price
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if positions and (
            exit_signal or any(
                risk_price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100)
                for position in positions
            )
        ):
            self._exit_latched = True
            self._entry_blocked = enter

        if self._exit_latched:
            if working or inflight:
                # 先撤仍在工作的开仓单。撤单与成交竞态结束后再读取实际仓位。
                for order in working:
                    if not order.is_reduce_only and order.client_order_id not in self._cancel_requested:
                        self._cancel_requested.add(order.client_order_id)
                        self.cancel_order(order)
                return
            if positions:
                if not self._close_requested:
                    self._close_requested = True
                    for position in positions:
                        self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
            self._close_requested = False
            self._cancel_requested.clear()
            return
        if positions or working or inflight:
            return
        if enter and not self._entry_blocked:
            # 每个连续信号只提交一次。定量拒绝、订单拒绝或安全退出后需等待信号复位。
            self._entry_blocked = True
            self._submit_entry(price)

    def _submit_entry(self, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            budget = snapshot.current_equity * float(self.config.leverage)
            nominal = float(self.config.entry_base_quantity) * price
            size_multiplier = nominal / budget if budget > 0 else 1.0
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(
                    int(raw) if self.config.instrument_id.venue.value == "ALPACA" else raw,
                    round_down=True,
                ),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error,
            )
            return
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": float(quantity),
            },
        )
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = JanuaryHighSignal()
        self._known_close: float | None = None
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False


    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            self.on_order_rejected(event)


    def on_order_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only:
                # 平仓终结但未成交时，保留保护意图并在下根按实际余仓重试。
                self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
