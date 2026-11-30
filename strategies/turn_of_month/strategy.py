from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from zoneinfo import ZoneInfo

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


NEW_YORK = ZoneInfo("America/New_York")


def nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    """返回某月第 occurrence 个 weekday；weekday 与 date.weekday 一致。"""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (occurrence - 1))


def last_weekday(year: int, month: int, weekday: int) -> date:
    """返回某月最后一个指定星期。"""
    first_next = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    current = first_next - timedelta(days=1)
    return current - timedelta(days=(current.weekday() - weekday) % 7)


def easter_sunday(year: int) -> date:
    """使用 Gregorian computus 计算复活节，供 Good Friday 休市判断。"""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def observed(day: date) -> date:
    """按美股固定日期假日的周末顺延/提前规则返回观察日。"""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def nyse_holidays(year: int) -> set[date]:
    """返回本策略评估所需的常规 NYSE 全日休市日期。"""
    holidays = {
        observed(date(year, 1, 1)),
        nth_weekday(year, 1, 0, 3),
        nth_weekday(year, 2, 0, 3),
        easter_sunday(year) - timedelta(days=2),
        last_weekday(year, 5, 0),
        observed(date(year, 7, 4)),
        nth_weekday(year, 9, 0, 1),
        nth_weekday(year, 11, 3, 4),
        observed(date(year, 12, 25)),
    }
    if year >= 2022:
        holidays.add(observed(date(year, 6, 19)))
    # 次年元旦落在周六时，本年最后一个周五提前休市。
    next_new_year = observed(date(year + 1, 1, 1))
    if next_new_year.year == year:
        holidays.add(next_new_year)
    return holidays


def is_nyse_trading_day(day: date) -> bool:
    """判断常规 NYSE 交易日；本评估区间不包含临时全国停市。"""
    return day.weekday() < 5 and day not in nyse_holidays(day.year)


def is_last_trading_day_of_month(day: date) -> bool:
    """当前日为交易日且下一交易日跨月时返回 True。"""
    if not is_nyse_trading_day(day):
        return False
    next_day = day + timedelta(days=1)
    while not is_nyse_trading_day(next_day):
        next_day += timedelta(days=1)
    return next_day.month != day.month


STRATEGY_SLUG = "turn-of-month"

def _validate_managed_bounds(config, *, max_order_fraction: float = 1.0) -> None:
    """Reject a preset that cannot fit one order inside the equity cap."""
    if float(config.order_fraction) > max_order_fraction:
        raise ValueError("order_fraction exceeds the strategy envelope")
    if float(config.stop_loss_pct) >= 1.0:
        raise ValueError("stop_loss_pct must be < 1")
    equivalent = config.max_equivalent_leverage if config.max_equivalent_leverage is not None else config.leverage
    if float(config.order_fraction) * float(config.leverage) > float(equivalent) + 1e-9:
        raise ValueError("order_fraction exceeds the equivalent leverage cap")


def protective_stop_hit(*, side: str, entry: float, price: float, stop_loss_pct: float) -> bool:
    """True when price has moved against the average entry by the configured fraction."""
    if entry <= 0.0 or price <= 0.0 or stop_loss_pct <= 0.0 or stop_loss_pct >= 1.0:
        return False
    if side == "LONG":
        return price <= entry * (1.0 - stop_loss_pct)
    if side == "SHORT":
        return price >= entry * (1.0 + stop_loss_pct)
    return False

class TurnOfMonthConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """SPY 月末效应配置。"""

    instrument_id: InstrumentId
    daily_bar_type: BarType
    trigger_bar_type: BarType
    exit_counter: PositiveInt = 3
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 10
    evaluation_start_ns: int = 0


class TurnOfMonth(Strategy):
    """月末交易日开盘后买入 SPY，并在日线计数严格大于 3 时退出。"""

    def __init__(self, config: TurnOfMonthConfig) -> None:
        super().__init__(config)
        if config.daily_bar_type.instrument_id != config.instrument_id:
            raise ValueError("daily_bar_type must belong to instrument_id")
        if config.trigger_bar_type.instrument_id != config.instrument_id:
            raise ValueError("trigger_bar_type must belong to instrument_id")
        _validate_managed_bounds(config)
        self._instrument: Instrument | None = None
        self._latest_price: float | None = None
        self._last_entry_month: tuple[int, int] | None = None
        self._days = 0

    def on_start(self) -> None:
        self._instrument = self.cache.instrument(self.config.instrument_id)
        if self._instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in (self.config.daily_bar_type, self.config.trigger_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._latest_price = data.close.as_double()

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.trigger_bar_type:
            self._on_trigger_bar(bar)
        elif bar.bar_type == self.config.daily_bar_type:
            self._on_daily_bar(bar)

    def _on_trigger_bar(self, bar: Bar) -> None:
        self._latest_price = bar.close.as_double()
        if self._exit_if_stopped(self.config.instrument_id, self._latest_price):
            return
        if bar.ts_event < int(self.config.evaluation_start_ns) or self._has_active_orders():
            return
        current = datetime.fromtimestamp(bar.ts_event / 1e9, tz=NEW_YORK)
        month = current.year, current.month
        if month == self._last_entry_month or not is_last_trading_day_of_month(current.date()):
            return
        self._last_entry_month = month
        if not self.portfolio.is_flat(self.config.instrument_id):
            return
        self._enter()

    def _on_daily_bar(self, bar: Bar) -> None:
        self._latest_price = bar.close.as_double()
        if bar.ts_event < int(self.config.evaluation_start_ns):
            return
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return
        self._days += 1
        if self._days > int(self.config.exit_counter) and not self._has_active_orders():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter(self) -> None:
        instrument = self._instrument
        price = self._latest_price
        if instrument is None or price is None or price <= 0.0:
            return
        quantity = self._sized_quantity(instrument, price)
        if quantity is None or float(quantity) <= 0.0:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=instrument.id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        ))

    def _has_active_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )


    def _exposure_ids(self) -> list:
        if hasattr(self.config, "instrument_ids"):
            return list(self.config.instrument_ids)
        return [self.config.instrument_id]

    def _sized_quantity(self, instrument, price: float, *, size_multiplier: float = 1.0, reserved_extra: float = 0.0):
        """Size one opening from the Runtime snapshot. Exits do not call this."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio,
                self.cache,
                self._exposure_ids(),
                fallback_price=price,
            )
            multiplier = float(instrument.multiplier)
            reserved = snapshot.reserved_open_order_exposure + reserved_extra
            decision = capital_fraction_decision(
                initial_capital=self.config.initial_capital,
                leverage=self.config.leverage,
                order_fraction=self.config.order_fraction,
                max_total_exposure_fraction=self.config.max_total_exposure_fraction,
                max_equivalent_leverage=self.config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=multiplier,
                strategy_size_multiplier=size_multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(instrument.id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(instrument.id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
            },
        )
        return quantity

    def _exit_if_stopped(self, instrument_id, price: float) -> bool:
        """Close the actual position reduce-only after the protective stop."""
        positions = list(self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id))
        hit = False
        for position in positions:
            if position.is_long:
                side = "LONG"
            elif position.is_short:
                side = "SHORT"
            else:
                continue
            if protective_stop_hit(
                side=side,
                entry=float(position.avg_px_open),
                price=price,
                stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                hit = True
                break
        if not hit:
            return False
        self.cancel_all_orders(instrument_id)
        self.close_all_positions(instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.daily_bar_type)
        self.unsubscribe_bars(self.config.trigger_bar_type)

    def on_reset(self) -> None:
        self._latest_price = None
        self._last_entry_month = None
        self._days = 0
