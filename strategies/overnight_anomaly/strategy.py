from __future__ import annotations

from datetime import datetime
from datetime import date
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


def is_opening_minute(timestamp_ns: int) -> bool:
    """Alpaca 常规交易时段首根分钟 bar 的事件时间为纽约 09:30。"""
    current = datetime.fromtimestamp(timestamp_ns / 1e9, tz=NEW_YORK)
    return current.hour == 9 and current.minute == 30


def nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    """返回某月第 occurrence 个指定星期。"""
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1))


def observed(day: date) -> date:
    """返回固定日期假日的观察日。"""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def is_early_close(day: date) -> bool:
    """覆盖评估区间内 NYSE 的 Thanksgiving、Independence 与 Christmas 提前收盘。"""
    thanksgiving = nth_weekday(day.year, 11, 3, 4)
    independence_observed = observed(date(day.year, 7, 4))
    return day in {
        thanksgiving + timedelta(days=1),
        independence_observed - timedelta(days=1),
        date(day.year, 12, 24),
    } and day.weekday() < 5


def is_closing_minute(timestamp_ns: int) -> bool:
    """识别常规 15:59 或提前收盘日 12:59 的最后一分钟。"""
    current = datetime.fromtimestamp(timestamp_ns / 1e9, tz=NEW_YORK)
    close_hour = 12 if is_early_close(current.date()) else 15
    return current.hour == close_hour and current.minute == 59


STRATEGY_SLUG = "overnight-anomaly"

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

class OvernightAnomalyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """SPY 隔夜收益策略配置。"""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 10
    evaluation_start_ns: int = 0


class OvernightAnomaly(Strategy):
    """每个完成日线收盘价买入 SPY，并在下一常规交易日首分钟卖出。"""

    def __init__(self, config: OvernightAnomalyConfig) -> None:
        super().__init__(config)
        if config.bar_type.instrument_id != config.instrument_id:
            raise ValueError("bar_type must belong to instrument_id")
        _validate_managed_bounds(config)
        self._instrument: Instrument | None = None
        self._latest_price: float | None = None

    def on_start(self) -> None:
        self._instrument = self.cache.instrument(self.config.instrument_id)
        if self._instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._latest_price = data.close.as_double()

    def on_bar(self, bar: Bar) -> None:
        if bar.ts_event < int(self.config.evaluation_start_ns):
            return
        if bar.bar_type != self.config.bar_type:
            return
        self._latest_price = bar.close.as_double()
        if self._exit_if_stopped(self.config.instrument_id, self._latest_price):
            return
        if is_opening_minute(bar.ts_event) and self.portfolio.is_net_long(self.config.instrument_id) \
                and not self._has_active_orders():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_closing_minute(bar.ts_event) and self.portfolio.is_flat(self.config.instrument_id) \
                and not self._has_active_orders():
            self._enter()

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._latest_price = None
