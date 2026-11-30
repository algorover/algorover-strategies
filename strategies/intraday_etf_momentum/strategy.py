from __future__ import annotations

from dataclasses import dataclass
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


def bar_is_current(*, ts_event: int, now_ns: int, interval_ns: int) -> bool:
    """休市启动时的旧 K 线不能当作当前入场信号。"""
    if ts_event <= 0 or now_ns <= 0 or interval_ns <= 0:
        return False
    age = now_ns - ts_event
    return -interval_ns <= age <= interval_ns * 3


def sign(value: float) -> int:
    """与源码 lambda 一致，正负返回 1/-1，零返回 0。"""
    return 1 if value > 0.0 else -1 if value < 0.0 else 0


def nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1))


def observed(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def close_minutes(day: date) -> int:
    """返回纽约午夜起算的收盘分钟，覆盖当前评估区间提前收盘日。"""
    thanksgiving = nth_weekday(day.year, 11, 3, 4)
    early = day in {
        thanksgiving + timedelta(days=1),
        observed(date(day.year, 7, 4)) - timedelta(days=1),
        date(day.year, 12, 24),
    } and day.weekday() < 5
    return (13 if early else 16) * 60


# 退出按时钟触发：收盘前 1 分钟平仓，收盘前 30 秒复查重试，收盘时刻对仍未完成的退出告警。
SESSION_EXIT_LEAD_NS = 60 * 1_000_000_000
SESSION_RETRY_LEAD_NS = 30 * 1_000_000_000


def session_close_ns(day: date) -> int:
    """纽约本地收盘时刻（含提前收盘日）对应的 UTC 纳秒。"""
    minutes = close_minutes(day)
    moment = datetime(day.year, day.month, day.day, minutes // 60, minutes % 60, tzinfo=NEW_YORK)
    return int(moment.timestamp()) * 1_000_000_000


def next_session_checkpoints(now_ns: int) -> tuple[int, int, int]:
    """返回 now 之后第一个工作日的 (退出, 重试, 收盘) 时刻（UTC 纳秒）。

    休市日不在这里排除：当天没有持仓时回调什么都不做。
    """
    day = datetime.fromtimestamp(now_ns / 1e9, tz=NEW_YORK).date()
    for _ in range(10):
        if day.weekday() < 5:
            close = session_close_ns(day)
            if close - SESSION_EXIT_LEAD_NS > now_ns:
                return close - SESSION_EXIT_LEAD_NS, close - SESSION_RETRY_LEAD_NS, close
        day += timedelta(days=1)
    raise ValueError("no weekday found within ten days")


STRATEGY_SLUG = "intraday-etf-momentum"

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


@dataclass
class SessionState:
    day: date | None = None
    bars_seen: int = 0
    yesterday_close: float | None = None
    last_close: float | None = None
    morning_return: float = 0.0
    entered: bool = False


class IntradayEtfMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """三只 ETF 尾盘动量配置。"""

    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    return_bar_count: PositiveInt = 30
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 10
    evaluation_start_ns: int = 0


class IntradayEtfMomentum(Strategy):
    """按开盘前 30 分钟方向交易 SPY、IWM、IYR 的最后 30 分钟。"""

    def __init__(self, config: IntradayEtfMomentumConfig) -> None:
        super().__init__(config)
        if len(config.instrument_ids) != 3 or len(config.bar_types) != 3:
            raise ValueError("the strategy requires exactly three matching markets")
        if len(set(config.instrument_ids)) != 3:
            raise ValueError("instrument_ids must be unique")
        if any(bar_type.instrument_id != instrument_id for instrument_id, bar_type in zip(
            config.instrument_ids, config.bar_types,
        )):
            raise ValueError("each bar_type must belong to the matching instrument_id")
        _validate_managed_bounds(config)
        self._instruments: list[Instrument] = []
        self._states = [SessionState() for _ in config.instrument_ids]

    def on_start(self) -> None:
        instruments = [self.cache.instrument(item) for item in self.config.instrument_ids]
        if any(item is None for item in instruments):
            self.log.error("SPY, IWM or IYR is unavailable")
            self.stop()
            return
        self._instruments = [item for item in instruments if item is not None]
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in self.config.bar_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)
        self._schedule_session_checkpoints()

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._ingest(data, evaluate=False)

    def on_bar(self, bar: Bar) -> None:
        self._ingest(bar, evaluate=True)

    def _ingest(self, bar: Bar, *, evaluate: bool) -> None:
        try:
            index = self.config.bar_types.index(bar.bar_type)
        except ValueError:
            return
        if evaluate:
            interval_ns = int(bar.bar_type.spec.timedelta.total_seconds() * 1_000_000_000)
            if not bar_is_current(
                ts_event=int(bar.ts_event),
                now_ns=self.clock.timestamp_ns(),
                interval_ns=interval_ns,
            ):
                return
        state = self._states[index]
        current = datetime.fromtimestamp(bar.ts_event / 1e9, tz=NEW_YORK)
        current_day = current.date()
        if state.day != current_day:
            if state.last_close is not None:
                state.yesterday_close = state.last_close
            state.day = current_day
            state.bars_seen = 0
            state.morning_return = 0.0
            state.entered = False
        close = bar.close.as_double()
        state.last_close = close
        state.bars_seen += 1
        if state.bars_seen == int(self.config.return_bar_count) and state.yesterday_close:
            state.morning_return = close / state.yesterday_close - 1.0
        if not evaluate or bar.ts_event < int(self.config.evaluation_start_ns):
            return
        if self._exit_if_stopped(self.config.instrument_ids[index], close):
            state.entered = True
            return

        minute = current.hour * 60 + current.minute
        session_close = close_minutes(current_day)
        entry_minute = session_close - int(self.config.return_bar_count) - 1
        if minute >= entry_minute and minute < session_close - 1 and not state.entered:
            state.entered = True
            direction = sign(state.morning_return)
            if direction != 0 and not self._has_active_orders(index):
                self._enter(index, direction, close)
        if minute >= session_close - 1 and not self._has_active_orders(index):
            instrument_id = self.config.instrument_ids[index]
            if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)

    def _enter(self, index: int, direction: int, price: float) -> None:
        instrument = self._instruments[index]
        if price <= 0.0:
            return
        quantity = self._sized_quantity(instrument, price, size_multiplier=1.0 / 3.0)
        if quantity is None or float(quantity) <= 0.0:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=instrument.id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
        ))

    def _has_active_orders(self, index: int) -> bool:
        instrument_id = self.config.instrument_ids[index]
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _set_alert(self, name: str, when_ns: int, callback) -> None:
        if name not in self.clock.timer_names:
            self.clock.set_time_alert_ns(name, when_ns, callback=callback)

    def _schedule_session_checkpoints(self) -> None:
        """按时钟安排收盘前退出，不依赖 K 线到达。

        Alpaca 的 K 线时间戳是区间开始，纽约 15:59 这根要到 16:00 之后才会产生，
        只靠 on_bar 退出的单子一定在收盘后才提交（EP-406）。
        """
        exit_ns, retry_ns, close_ns = next_session_checkpoints(self.clock.timestamp_ns())
        self._set_alert(f"intraday-etf-exit-{exit_ns}", exit_ns, self._on_session_exit)
        self._set_alert(f"intraday-etf-retry-{retry_ns}", retry_ns, self._on_session_exit)
        self._set_alert(f"intraday-etf-close-{close_ns}", close_ns, self._on_session_close)

    def _on_session_exit(self, event) -> None:
        for instrument_id in self.config.instrument_ids:
            try:
                self._flatten_for_session_close(instrument_id)
            except Exception as error:  # 一个标的出错不能让其余标的隔夜
                self.log.error(f"INTRADAY_EXIT_FAILED {instrument_id}: {error!r}")

    def _on_session_close(self, event) -> None:
        try:
            self._report_unfinished_exit()
        finally:
            self._schedule_session_checkpoints()

    def _working_orders(self, instrument_id) -> list:
        orders = {}
        for order in self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id):
            orders[order.client_order_id] = order
        for order in self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            orders[order.client_order_id] = order
        return list(orders.values())

    def _flatten_for_session_close(self, instrument_id) -> None:
        working = self._working_orders(instrument_id)
        for order in working:
            # 尚未成交的开仓单不能在收盘前后再增加敞口；已在途的减仓单保留。
            if not order.is_reduce_only and not order.is_pending_cancel:
                self.cancel_order(order)
        if any(order.is_reduce_only for order in working):
            return
        if self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id):
            self.close_all_positions(instrument_id, reduce_only=True)

    def _report_unfinished_exit(self) -> None:
        for instrument_id in self.config.instrument_ids:
            positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
            working = self._working_orders(instrument_id)
            if positions or working:
                self.log.error(
                    f"INTRADAY_EXIT_INCOMPLETE {instrument_id}: "
                    f"{len(positions)} open position(s), {len(working)} working order(s) at the session close",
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
        for instrument_id, bar_type in zip(self.config.instrument_ids, self.config.bar_types):
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._states = [SessionState() for _ in self.config.instrument_ids]
