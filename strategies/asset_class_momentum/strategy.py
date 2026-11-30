from __future__ import annotations

from collections import deque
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


def rank_momentum(closes: list[list[float]], period: int, top_n: int) -> tuple[int, ...] | None:
    """按 QuantConnect Momentum 的绝对价格变化排序并返回前 N 个索引。"""
    if period <= 0 or top_n <= 0 or top_n > len(closes):
        raise ValueError("invalid period or top_n")
    if any(len(series) < period + 1 for series in closes):
        return None
    scores = [series[-1] - series[-period - 1] for series in closes]
    return tuple(sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:top_n])


STRATEGY_SLUG = "asset-class-momentum"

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

class AssetClassMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """五类 ETF 月度动量轮动配置。"""

    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    momentum_period: PositiveInt = 252
    top_n: PositiveInt = 3
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 500
    evaluation_start_ns: int = 0


class AssetClassMomentum(Strategy):
    """每月等权持有 SPY、EFA、BND、VNQ、GSG 中绝对动量最高的三只。"""

    def __init__(self, config: AssetClassMomentumConfig) -> None:
        super().__init__(config)
        if len(config.instrument_ids) != 5 or len(config.bar_types) != 5:
            raise ValueError("the strategy requires exactly five matching markets")
        if len(set(config.instrument_ids)) != 5 or config.top_n > 5:
            raise ValueError("instrument_ids must be unique and top_n must not exceed five")
        if any(bar_type.instrument_id != instrument_id for instrument_id, bar_type in zip(
            config.instrument_ids, config.bar_types,
        )):
            raise ValueError("each bar_type must belong to the matching instrument_id")
        _validate_managed_bounds(config)

        self._instruments: list[Instrument] = []
        self._closes = [deque(maxlen=int(config.momentum_period) + 1) for _ in config.instrument_ids]
        self._pending_bars: dict[int, dict[int, float]] = {}
        self._latest_prices: list[float | None] = [None] * len(config.instrument_ids)
        self._last_timestamp = -1
        self._last_rebalance_month: tuple[int, int] | None = None
        self._current_targets: tuple[int, ...] = ()
        self._pending_targets: tuple[int, ...] | None = None

    def on_start(self) -> None:
        instruments = [self.cache.instrument(item) for item in self.config.instrument_ids]
        if any(item is None for item in instruments):
            self.log.error("One or more asset-class momentum markets are unavailable")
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
        if len(pending) != len(self.config.bar_types):
            return
        prices = [pending[item] for item in range(len(self.config.bar_types))]
        self._pending_bars.pop(int(bar.ts_event), None)
        if bar.ts_event <= self._last_timestamp:
            return
        self._last_timestamp = int(bar.ts_event)
        for item, price in enumerate(prices):
            self._closes[item].append(price)
            self._latest_prices[item] = price
        if not evaluate or bar.ts_event < int(self.config.evaluation_start_ns):
            return
        for index, price in enumerate(prices):
            if self._exit_if_stopped(self.config.instrument_ids[index], price):
                return

        current = datetime.fromtimestamp(bar.ts_event / 1e9, tz=NEW_YORK)
        month = current.year, current.month
        if month == self._last_rebalance_month:
            return
        targets = rank_momentum(
            [list(series) for series in self._closes],
            int(self.config.momentum_period),
            int(self.config.top_n),
        )
        # 指标未就绪或仍有活动订单时不锁定月份，同月数据补齐后重新评估。
        if targets is None or self._has_active_orders():
            return
        self._last_rebalance_month = month
        if targets == self._current_targets:
            return
        self._rotate(targets)

    def _rotate(self, targets: tuple[int, ...]) -> None:
        open_indices = tuple(
            index for index, item in enumerate(self.config.instrument_ids)
            if self.portfolio.is_net_long(item) or self.portfolio.is_net_short(item)
        )
        if open_indices:
            self._pending_targets = targets
            for index in open_indices:
                self.close_all_positions(self.config.instrument_ids[index], reduce_only=True)
            return
        self._enter_targets(targets)

    def on_position_closed(self, event) -> None:
        """等旧组合全部平仓后，再按三等份可用现金建立新组合。"""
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

    def _enter_targets(self, targets: tuple[int, ...]) -> None:
        if not targets:
            self._current_targets = ()
            return
        size_multiplier = 1.0 / len(targets)
        reserved_extra = 0.0
        submitted: list[int] = []
        for index in targets:
            instrument = self._instruments[index]
            price = self._latest_prices[index]
            if price is None or price <= 0.0:
                continue
            quantity = self._sized_quantity(
                instrument,
                price,
                size_multiplier=size_multiplier,
                reserved_extra=reserved_extra,
            )
            if quantity is None or float(quantity) <= 0.0:
                continue
            reserved_extra += float(quantity) * price * float(instrument.multiplier)
            self.submit_order(self.order_factory.market(
                instrument_id=instrument.id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ))
            submitted.append(index)
        self._current_targets = tuple(submitted)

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

    def on_reset(self) -> None:
        for series in self._closes:
            series.clear()
        self._pending_bars.clear()
        self._latest_prices = [None] * len(self.config.instrument_ids)
        self._last_timestamp = -1
        self._last_rebalance_month = None
        self._current_targets = ()
        self._pending_targets = None
