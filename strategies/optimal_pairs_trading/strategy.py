from __future__ import annotations

from collections import deque
from datetime import datetime
from decimal import Decimal
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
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

from strategies.optimal_pairs_trading.model import TrainedPairModel
from strategies.optimal_pairs_trading.model import train_pair_model


NEW_YORK = ZoneInfo("America/New_York")


STRATEGY_SLUG = "optimal-pairs-trading"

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

class OptimalPairsTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """GLD/SLV OU 最优停止配对配置。"""

    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    lookback: PositiveInt = 252
    allocation_steps: PositiveInt = 100
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 500
    evaluation_start_ns: int = 0


class OptimalPairsTrading(Strategy):
    """季度训练 GLD/SLV OU 模型，并按最优停止阈值开平配对仓位。"""

    def __init__(self, config: OptimalPairsTradingConfig) -> None:
        super().__init__(config)
        if len(config.instrument_ids) != 2 or len(config.bar_types) != 2:
            raise ValueError("the strategy requires exactly two matching markets")
        if len(set(config.instrument_ids)) != 2:
            raise ValueError("instrument_ids must be unique")
        if any(bar_type.instrument_id != instrument_id for instrument_id, bar_type in zip(
            config.instrument_ids, config.bar_types,
        )):
            raise ValueError("each bar_type must belong to the matching instrument_id")
        _validate_managed_bounds(config)
        self._instruments: list[Instrument] = []
        self._times: deque[datetime] = deque(maxlen=int(config.lookback))
        self._closes = [deque(maxlen=int(config.lookback)) for _ in config.instrument_ids]
        self._pending_bars: dict[int, dict[int, float]] = {}
        self._model: TrainedPairModel | None = None
        self._model_state: dict[str, float] | None = None
        self._last_timestamp = -1
        self._last_training_quarter: tuple[int, int] | None = None
        self._entry_blocked = False
        self._pair_entry_orders: dict[str, str] = {}
        self._pair_broken = False

    def on_start(self) -> None:
        self._restore_model()
        instruments = [self.cache.instrument(item) for item in self.config.instrument_ids]
        if any(item is None for item in instruments):
            self.log.error("GLD or SLV is unavailable")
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
        prices = [pending[item] for item in range(2)]
        self._pending_bars.pop(int(bar.ts_event), None)
        if bar.ts_event <= self._last_timestamp:
            return
        self._last_timestamp = int(bar.ts_event)
        current = datetime.fromtimestamp(bar.ts_event / 1e9, tz=NEW_YORK)

        # QuantConnect 在季度首月月初、当日行情到达前，使用此前 252 根日线重训。
        if evaluate and bar.ts_event >= int(self.config.evaluation_start_ns):
            self._train_if_due(current)
        self._times.append(current)
        for item, price in enumerate(prices):
            self._closes[item].append(price)
        if evaluate and self._pair_broken:
            self._unwind_pair()
        if not evaluate or bar.ts_event < int(self.config.evaluation_start_ns) or self._model is None:
            return
        if self._has_active_orders():
            return
        for index, price in enumerate(prices):
            if self._exit_if_stopped(self.config.instrument_ids[index], price):
                self._liquidate()
                self._entry_blocked = False
                return
        value = self._model.value(prices[0], prices[1])
        if not self._is_invested() and value <= self._model.entry:
            if self._entry_blocked:
                return
            if not self._enter(prices):
                self._entry_blocked = True
        else:
            if value > self._model.entry:
                self._entry_blocked = False
            if self._is_invested() and value >= self._model.exit:
                self._liquidate()

    def _train_if_due(self, current: datetime) -> None:
        quarter = current.year, (current.month - 1) // 3
        if current.month % 3 != 1 or quarter == self._last_training_quarter:
            return
        self._last_training_quarter = quarter
        if len(self._times) != int(self.config.lookback):
            return
        elapsed_days = (self._times[-1] - self._times[0]).days
        try:
            self._remember_model(train_pair_model(
                np.asarray(self._closes[0], dtype=float),
                np.asarray(self._closes[1], dtype=float),
                elapsed_days,
                int(self.config.allocation_steps),
            ))
        except (ArithmeticError, ValueError, FloatingPointError) as exc:
            # 与源策略一致：模型不可解时 fail-closed，并清理已有配对仓位。
            self.log.warning(f"Optimal pair model training failed: {exc}")
            self._remember_model(None)
            if self._is_invested():
                self._liquidate()

    def _remember_model(self, model: TrainedPairModel | None) -> None:
        self._model = model
        if model is None:
            self._model_state = None
            return
        self._model_state = {
            "allocation_b": float(model.allocation_b),
            "initial_price_a": float(model.initial_price_a),
            "initial_price_b": float(model.initial_price_b),
            "entry": float(model.entry),
            "exit": float(model.exit),
        }

    def _restore_model(self) -> None:
        """自动恢复丢弃 TrainedPairModel；用已保存的标量重建退出阈值。"""
        if self._model is not None or not isinstance(self._model_state, dict):
            return
        try:
            self._model = TrainedPairModel(
                allocation_b=float(self._model_state["allocation_b"]),
                initial_price_a=float(self._model_state["initial_price_a"]),
                initial_price_b=float(self._model_state["initial_price_b"]),
                entry=float(self._model_state["entry"]),
                exit=float(self._model_state["exit"]),
            )
        except (KeyError, TypeError, ValueError):
            self._model = None

    def _enter(self, prices: list[float]) -> bool:
        if self._model is None:
            return False
        weights = (1.0, float(self._model.allocation_b))
        weight_sum = sum(weights)
        sides = (OrderSide.BUY, OrderSide.SELL)
        planned = []
        reserved_extra = 0.0
        # Scale the hedge to the equity cap. The old cash balance times (1 + allocation)
        # asked for more than the account. The ratio between the legs stays the same.
        for instrument, price, weight, side in zip(self._instruments, prices, weights, sides):
            if price <= 0.0:
                return False
            quantity = self._sized_quantity(
                instrument,
                price,
                size_multiplier=weight / weight_sum,
                reserved_extra=reserved_extra,
            )
            if quantity is None or float(quantity) <= 0.0:
                return False
            reserved_extra += float(quantity) * price * float(instrument.multiplier)
            planned.append((instrument, quantity, side))
        self._pair_entry_orders = {}
        self._pair_broken = False
        for instrument, quantity, side in planned:
            order = self.order_factory.market(
                instrument_id=instrument.id,
                order_side=side,
                quantity=quantity,
            )
            self._pair_entry_orders[str(order.client_order_id)] = str(instrument.id)
            self.submit_order(order)
        return True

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

    def _liquidate(self) -> None:
        for instrument_id in self.config.instrument_ids:
            if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)

    def _is_invested(self) -> bool:
        return any(
            self.portfolio.is_net_long(item) or self.portfolio.is_net_short(item)
            for item in self.config.instrument_ids
        )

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
        for instrument_id, bar_type in zip(self.config.instrument_ids, self.config.bar_types):
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._times.clear()
        for series in self._closes:
            series.clear()
        self._pending_bars.clear()
        self._remember_model(None)
        self._last_timestamp = -1
        self._last_training_quarter = None
        self._entry_blocked = False
        self._pair_entry_orders = {}
        self._pair_broken = False
