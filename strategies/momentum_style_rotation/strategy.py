from __future__ import annotations

from collections import deque
from datetime import datetime
from decimal import Decimal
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


def rank_style_momentum(closes: list[list[float]], period: int) -> tuple[int, ...] | None:
    """按 QuantConnect MOM 的绝对价格变化从低到高返回六只 ETF 索引。"""
    if period <= 0:
        raise ValueError("period must be positive")
    if len(closes) != 6 or any(len(series) < period + 1 for series in closes):
        return None
    scores = [series[-1] - series[-period - 1] for series in closes]
    return tuple(sorted(range(6), key=lambda index: (scores[index], index)))


def source_long_short_targets(ranking: tuple[int, ...]) -> tuple[int, int]:
    """返回可执行源码的多空方向：做多最低 MOM、做空最高 MOM。"""
    if len(ranking) != 6:
        raise ValueError("ranking must contain six markets")
    return ranking[0], ranking[-1]


def is_month_start_candidate(day_of_month: int) -> bool:
    """美股月首交易日必在首周；评估从月中开始时不得补触发。"""
    return 1 <= day_of_month <= 7


STRATEGY_SLUG = "momentum-style-rotation"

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

class MomentumStyleRotationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """六只风格 ETF 的月度多空轮动配置。"""

    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    trigger_bar_type: BarType
    momentum_period: PositiveInt = 240
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 500
    evaluation_start_ns: int = 0


class MomentumStyleRotation(Strategy):
    """每月做多最低 240 日 MOM 风格 ETF，并做空最高 MOM 风格 ETF。"""

    def __init__(self, config: MomentumStyleRotationConfig) -> None:
        super().__init__(config)
        if len(config.instrument_ids) != 6 or len(config.bar_types) != 6:
            raise ValueError("the strategy requires exactly six matching markets")
        if len(set(config.instrument_ids)) != 6:
            raise ValueError("instrument_ids must be unique")
        if any(bar_type.instrument_id != instrument_id for instrument_id, bar_type in zip(
            config.instrument_ids, config.bar_types,
        )):
            raise ValueError("each bar_type must belong to the matching instrument_id")
        if config.trigger_bar_type.instrument_id != config.instrument_ids[0]:
            raise ValueError("trigger_bar_type must belong to the first instrument")
        _validate_managed_bounds(config, max_order_fraction=0.5)

        self._instruments: list[Instrument] = []
        self._pending_bars: dict[int, dict[int, float]] = {}
        self._daily_closes = [deque(maxlen=int(config.momentum_period) + 1) for _ in config.instrument_ids]
        self._last_month: tuple[int, int] | None = None
        self._latest_prices: list[float | None] = [None] * 6
        self._pending_targets: tuple[int, int] | None = None
        self._pair_entry_orders: dict[str, str] = {}
        self._pair_broken = False

    def on_start(self) -> None:
        instruments = [self.cache.instrument(item) for item in self.config.instrument_ids]
        if any(item is None for item in instruments):
            self.log.error("One or more style ETFs are unavailable")
            self.stop()
            return
        self._instruments = [item for item in instruments if item is not None]
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in self.config.bar_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)
        self.request_bars(self.config.trigger_bar_type, start=start)
        self.subscribe_bars(self.config.trigger_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type in self.config.bar_types:
            self._ingest_daily(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type in self.config.bar_types:
            self._ingest_daily(bar)
        elif bar.bar_type == self.config.trigger_bar_type:
            self._evaluate_month_start(bar)

    def _ingest_daily(self, bar: Bar) -> None:
        try:
            index = self.config.bar_types.index(bar.bar_type)
        except ValueError:
            return
        pending = self._pending_bars.setdefault(int(bar.ts_event), {})
        pending[index] = bar.close.as_double()
        if len(pending) != 6:
            return
        prices = [pending[item] for item in range(6)]
        self._pending_bars.pop(int(bar.ts_event), None)
        # 六只复权日线同日到齐后才推进 MOM，避免低流动 ETF 的分钟空洞污染排名。
        for item, close in enumerate(prices):
            self._daily_closes[item].append(close)
        self._latest_prices = prices

    def _evaluate_month_start(self, bar: Bar) -> None:
        if self._pair_broken:
            self._unwind_pair()
        if bar.ts_event < int(self.config.evaluation_start_ns):
            return
        for index, price in enumerate(self._latest_prices):
            if price is not None and self._exit_if_stopped(self.config.instrument_ids[index], price):
                return
        current = datetime.fromtimestamp(bar.ts_event / 1e9, tz=NEW_YORK)
        if not is_month_start_candidate(current.day):
            return
        month = current.year, current.month
        if month == self._last_month:
            return
        ranking = rank_style_momentum(
            [list(series) for series in self._daily_closes], int(self.config.momentum_period),
        )
        # 预热未完成或仍有活动订单时不消耗当月窗口，数据到齐后同一首周可以再评估。
        if ranking is None or self._has_active_orders():
            return
        self._last_month = month
        self._rotate(source_long_short_targets(ranking))

    def _rotate(self, targets: tuple[int, int]) -> None:
        has_positions = any(
            self.portfolio.is_net_long(item) or self.portfolio.is_net_short(item)
            for item in self.config.instrument_ids
        )
        if has_positions:
            self._pending_targets = targets
            for item in self.config.instrument_ids:
                self.close_all_positions(item, reduce_only=True)
            return
        self._enter_targets(targets)

    def on_position_closed(self, event) -> None:
        """两条旧腿全部平仓后，再建立新的 50% 多腿和 50% 空腿。"""
        if self._pending_targets is None or self._has_active_orders():
            return
        if any(
            self.portfolio.is_net_long(item) or self.portfolio.is_net_short(item)
            for item in self.config.instrument_ids
        ):
            return
        targets = self._pending_targets
        self._pending_targets = None
        self._enter_targets(targets)

    def _enter_targets(self, targets: tuple[int, int]) -> None:
        planned: list[tuple[Instrument, OrderSide, object]] = []
        reserved_extra = 0.0
        for index, side in ((targets[0], OrderSide.BUY), (targets[1], OrderSide.SELL)):
            instrument = self._instruments[index]
            price = self._latest_prices[index]
            if price is None or price <= 0.0:
                return
            quantity = self._sized_quantity(instrument, price, reserved_extra=reserved_extra)
            if quantity is None or float(quantity) <= 0.0:
                return
            reserved_extra += float(quantity) * price * float(instrument.multiplier)
            planned.append((instrument, side, quantity))
        self._pair_entry_orders = {}
        self._pair_broken = False
        for instrument, side, quantity in planned:
            order = self.order_factory.market(
                instrument_id=instrument.id,
                order_side=side,
                quantity=quantity,
            )
            self._pair_entry_orders[str(order.client_order_id)] = str(instrument.id)
            self.submit_order(order)

    # 两腿同时提交。一腿被拒绝、撤销或过期而配对还没建成时，不能留下另一腿的单边仓位：
    # 撤掉这组剩余的开仓单，平掉它们已经成交的部分；撤销确认前或之后才报来的成交同样处理（EP-385）。
    def on_order_denied(self, event) -> None:
        self._pair_leg_failed(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        self._pair_leg_failed(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        self._pair_leg_failed(event.client_order_id)

    def on_order_expired(self, event) -> None:
        self._pair_leg_failed(event.client_order_id)

    def on_order_accepted(self, event) -> None:
        if self._pair_broken and str(event.client_order_id) in self._pair_entry_orders:
            self._unwind_pair()

    def on_order_filled(self, event) -> None:
        if self._pair_broken and str(event.client_order_id) in self._pair_entry_orders:
            self._unwind_pair()

    def on_position_opened(self, event) -> None:
        if self._pair_broken and str(event.instrument_id) in self._pair_entry_orders.values():
            self._unwind_pair()

    def on_position_changed(self, event) -> None:
        if self._pair_broken and str(event.instrument_id) in self._pair_entry_orders.values():
            self._unwind_pair()

    def _pair_leg_failed(self, client_order_id) -> None:
        if str(client_order_id) not in self._pair_entry_orders:
            return
        if not self._pair_broken:
            self._pair_broken = True
            self.log.warning(f"Pair entry leg {client_order_id} did not complete; unwinding the pair")
        self._unwind_pair()

    def _unwind_pair(self) -> None:
        """撤掉失败配对剩余的开仓单，并为还没有平仓单覆盖的持仓补一张 reduce-only 市价单。

        可以重复调用：已在撤销中的开仓单不再撤，已提交未完成的平仓数量从待平数量里扣除。
        订单成交事件先于持仓更新送达，那一刻算不出的缺口由随后的持仓事件补上。
        """
        for value in sorted(set(self._pair_entry_orders.values())):
            instrument_id = InstrumentId.from_str(value)
            orders = self.cache.orders(instrument_id=instrument_id, strategy_id=self.id)
            for order in orders:
                if (
                    str(order.client_order_id) in self._pair_entry_orders
                    and order.is_open
                    and not order.is_pending_cancel
                ):
                    self.cancel_order(order)
            net = sum(
                (
                    position.signed_decimal_qty()
                    for position in self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
                ),
                Decimal(0),
            )
            if net == 0:
                continue
            side = OrderSide.SELL if net > 0 else OrderSide.BUY
            closing = sum(
                (
                    order.leaves_qty.as_decimal()
                    for order in orders
                    if order.is_reduce_only and order.side == side and not order.is_closed
                ),
                Decimal(0),
            )
            instrument = self.cache.instrument(instrument_id)
            if instrument is None or abs(net) <= closing:
                continue
            self.submit_order(self.order_factory.market(
                instrument_id=instrument_id,
                order_side=side,
                quantity=instrument.make_qty(abs(net) - closing),
                reduce_only=True,
            ))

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
        self._pending_targets = None
        for instrument_id, bar_type in zip(self.config.instrument_ids, self.config.bar_types):
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
            self.unsubscribe_bars(bar_type)
        self.unsubscribe_bars(self.config.trigger_bar_type)

    def on_reset(self) -> None:
        self._pending_bars.clear()
        for series in self._daily_closes:
            series.clear()
        self._last_month = None
        self._latest_prices = [None] * 6
        self._pending_targets = None
        self._pair_entry_orders = {}
        self._pair_broken = False
