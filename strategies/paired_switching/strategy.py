from __future__ import annotations

from collections import deque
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


def paired_performance(current_price: float, oldest_close: float) -> float:
    """保留源码的 `(当前价-旧收盘)/当前价` 公式，而非普通收益率。"""
    if current_price <= 0.0 or oldest_close <= 0.0:
        raise ValueError("prices must be positive")
    return (current_price - oldest_close) / current_price


def select_pair_target(
    current_prices: tuple[float, float], oldest_closes: tuple[float, float],
) -> int:
    """选择源码公式得分较高的资产；并列时稳定选择第一个。"""
    scores = tuple(
        paired_performance(current, oldest)
        for current, oldest in zip(current_prices, oldest_closes)
    )
    return 0 if scores[0] >= scores[1] else 1


def is_month_start_candidate(day_of_month: int) -> bool:
    """只允许首周触发 MonthStart，禁止在月末评估起点补调仓。"""
    return 1 <= day_of_month <= 7


STRATEGY_SLUG = "paired-switching"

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

class PairedSwitchingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """SPY/AGG 季度切换配置。"""

    instrument_ids: tuple[InstrumentId, InstrumentId]
    bar_types: tuple[BarType, BarType]
    lookback_days: PositiveInt = 90
    rebalance_months: PositiveInt = 3
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 100
    evaluation_start_ns: int = 0


class PairedSwitching(Strategy):
    """每三个月在 SPY 与 AGG 中持有源码 90 日得分更高的一只。"""

    def __init__(self, config: PairedSwitchingConfig) -> None:
        super().__init__(config)
        if len(config.instrument_ids) != 2 or len(config.bar_types) != 2:
            raise ValueError("the strategy requires exactly two matching markets")
        if config.instrument_ids[0] == config.instrument_ids[1]:
            raise ValueError("instrument_ids must be unique")
        if any(bar_type.instrument_id != instrument_id for instrument_id, bar_type in zip(
            config.instrument_ids, config.bar_types,
        )):
            raise ValueError("each bar_type must belong to the matching instrument_id")
        _validate_managed_bounds(config)

        self._instruments: list[Instrument] = []
        self._pending_bars: dict[int, dict[int, float]] = {}
        self._daily_closes = [deque() for _ in config.instrument_ids]
        self._active_date: date | None = None
        self._active_day_last: list[float | None] = [None, None]
        self._last_month: tuple[int, int] | None = None
        self._month_counter = -1
        self._current_target: int | None = None
        self._pending_target: int | None = None
        self._latest_prices: list[float | None] = [None, None]

    def on_start(self) -> None:
        instruments = [self.cache.instrument(item) for item in self.config.instrument_ids]
        if any(item is None for item in instruments):
            self.log.error("SPY or AGG is unavailable")
            self.stop()
            return
        self._instruments = [item for item in instruments if item is not None]
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in self.config.bar_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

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
        pending = self._pending_bars.setdefault(int(bar.ts_event), {})
        pending[index] = bar.close.as_double()
        if len(pending) != 2:
            return
        prices = [pending[0], pending[1]]
        self._pending_bars.pop(int(bar.ts_event), None)
        current = datetime.fromtimestamp(bar.ts_event / 1e9, tz=NEW_YORK)
        current_date = current.date()

        # 新交易日首个同步分钟到达时，把上一交易日最后一分钟固化为日收盘。
        if self._active_date is not None and current_date != self._active_date:
            for item, close in enumerate(self._active_day_last):
                if close is not None:
                    self._daily_closes[item].append((self._active_date, close))
            cutoff = current_date - timedelta(days=int(self.config.lookback_days) + 10)
            for series in self._daily_closes:
                while series and series[0][0] < cutoff:
                    series.popleft()
        if current_date != self._active_date:
            self._active_date = current_date
            self._active_day_last = [None, None]
        self._active_day_last = prices
        self._latest_prices = prices

        # 内部预热只构造 90 日历史；季度计数必须从正式评估首月的 0 开始。
        if not evaluate or bar.ts_event < int(self.config.evaluation_start_ns):
            return
        for index, price in enumerate(prices):
            if price is not None and self._exit_if_stopped(self.config.instrument_ids[index], price):
                return
        if not is_month_start_candidate(current.day):
            return
        month = current.year, current.month
        if month == self._last_month:
            return
        self._last_month = month
        self._month_counter += 1
        if self._month_counter % int(self.config.rebalance_months) != 0 or self._has_active_orders():
            return
        cutoff = current_date - timedelta(days=int(self.config.lookback_days))
        oldest: list[float] = []
        for series in self._daily_closes:
            candidate = next((close for day, close in series if day >= cutoff), None)
            if candidate is None:
                return
            oldest.append(candidate)
        target = select_pair_target((prices[0], prices[1]), (oldest[0], oldest[1]))
        self._rotate(target)

    def _rotate(self, target: int) -> None:
        other = 1 - target
        if self.portfolio.is_net_long(self.config.instrument_ids[target]) \
                and not self.portfolio.is_net_long(self.config.instrument_ids[other]):
            self._current_target = target
            return
        if any(
            self.portfolio.is_net_long(item) or self.portfolio.is_net_short(item)
            for item in self.config.instrument_ids
        ):
            self._pending_target = target
            for item in self.config.instrument_ids:
                self.close_all_positions(item, reduce_only=True)
            return
        self._enter(target)

    def on_position_closed(self, event) -> None:
        """旧资产平仓释放现金后再买入季度目标资产。"""
        if self._pending_target is None or self._has_active_orders():
            return
        if any(
            self.portfolio.is_net_long(item) or self.portfolio.is_net_short(item)
            for item in self.config.instrument_ids
        ):
            return
        target = self._pending_target
        self._pending_target = None
        self._enter(target)

    def _enter(self, target: int) -> None:
        instrument = self._instruments[target]
        price = self._latest_prices[target]
        if price is None or price <= 0.0:
            return
        quantity = self._sized_quantity(instrument, price)
        if quantity is None or float(quantity) <= 0.0:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=instrument.id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        ))
        self._current_target = target

    def _has_active_orders(self) -> bool:
        return any(
            self.cache.orders_open(instrument_id=item, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=item, strategy_id=self.id)
            for item in self.config.instrument_ids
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
        self._pending_target = None
        for instrument_id, bar_type in zip(self.config.instrument_ids, self.config.bar_types):
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._pending_bars.clear()
        for series in self._daily_closes:
            series.clear()
        self._active_date = None
        self._active_day_last = [None, None]
        self._last_month = None
        self._month_counter = -1
        self._current_target = None
        self._pending_target = None
        self._latest_prices = [None, None]
