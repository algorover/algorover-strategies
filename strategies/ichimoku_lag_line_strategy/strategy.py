from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, PositionSide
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

STRATEGY_SLUG = "ichimoku-lag-line-strategy"


class ChikouCloudCrossoverConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool
    allow_short: bool
    use_long_window: bool
    use_fixed_fractional: bool
    risk_pct: float
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class ChikouSignal:
    """以历史移位云带和两根连续站位决定信号，返回开仓风险距离。"""

    def __init__(self, config: ChikouCloudCrossoverConfig) -> None:
        self._config = config
        self._highs: deque[float] = deque(maxlen=208)
        self._lows: deque[float] = deque(maxlen=208)
        self._raw_cloud: deque[tuple[float,float]] = deque(maxlen=27)
        self._cloud: deque[tuple[float,float] | None] = deque(maxlen=27)
        self._lines: deque[tuple[float,float]] = deque(maxlen=27)
        self._long_span_b: deque[float] = deque(maxlen=105)
        self._previous_cloud_side = 0
        self._previous_line_side = 0

    @staticmethod
    def _side(price: float, band: tuple[float,float] | None) -> int:
        if band is None:
            return 0
        return int(price > max(band)) - int(price < min(band))

    def update(self, close: float, high: float, low: float) -> tuple[int,bool,bool,float]:
        self._highs.append(high)
        self._lows.append(low)
        highs, lows = list(self._highs), list(self._lows)

        def center(length: int) -> float:
            return (max(highs[-length:]) + min(lows[-length:])) / 2

        tenkan, kijun = center(9), center(26)
        self._raw_cloud.append(((tenkan+kijun)/2, center(52)))
        self._lines.append((tenkan,kijun))
        self._long_span_b.append(center(208))
        cloud = self._raw_cloud[0] if len(self._raw_cloud) == 27 else None
        self._cloud.append(cloud)

        # 云带已移 26 根，站位测试再移 26 根；转换/基准线只移一次。
        old_cloud = self._cloud[0] if len(self._cloud) == 27 else None
        old_lines = self._lines[0] if len(self._lines) == 27 else None
        cloud_side, line_side = self._side(close, old_cloud), self._side(close, old_lines)
        confirmed_cloud = cloud_side if cloud_side == self._previous_cloud_side else 0
        confirmed_line = line_side if line_side == self._previous_line_side else 0
        self._previous_cloud_side = cloud_side
        self._previous_line_side = line_side
        if cloud is None:
            return 0, False, False, 0.0

        direction, distance = 0, 0.0
        if confirmed_cloud == confirmed_line == 1 and tenkan > kijun and low > max(cloud):
            if self._config.allow_long and (not self._config.use_long_window
                   or (len(self._long_span_b) == 105 and close > self._long_span_b[0])):
                direction = 1
                distance = max(highs[-9:]) - min(kijun, min(lows[-104:]))
        if confirmed_cloud == confirmed_line == -1 and tenkan < kijun and high < min(cloud):
            if self._config.allow_short and (not self._config.use_long_window
                   or (len(self._long_span_b) == 105 and close < self._long_span_b[0])):
                direction = -1
                distance = max(kijun, max(highs[-104:])) - min(lows[-9:])
        return direction, confirmed_cloud == -1 and direction != -1, confirmed_cloud == 1 and direction != 1, distance


class ChikouCloudCrossover(Strategy):
    def __init__(self, config: ChikouCloudCrossoverConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not 0 <= config.risk_pct <= 100:
            raise ValueError("risk_pct must be between 0 and 100")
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
        self._last_price = price
        direction, close_long, close_short, self._risk_distance = self._signal.update(price, float(bar.high), float(bar.low))
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        stop_hit = any(self._stop_hit(position, price) for position in positions)
        if stop_hit:
            self._blocked_direction = direction
            self._exit_latched = True
            self._reversal = None
        side = None
        if direction and direction != self._blocked_direction:
            side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if not positions and not self._exit_latched:
            for order in working:
                if not order.is_reduce_only and (
                    (order.side == OrderSide.BUY and close_long)
                    or (order.side == OrderSide.SELL and close_short)
                ):
                    self._exit_latched = True
                    break
        if positions and not self._exit_latched:
            position = positions[0]
            long_position = position.side == PositionSide.LONG
            opposing = side == (OrderSide.SELL if long_position else OrderSide.BUY)
            exit_signal = close_long if long_position else close_short
            if opposing or exit_signal:
                self._exit_latched = True
                self._reversal = side if opposing else None
                self._reversal_ts = bar.ts_event
                self._reversal_distance = self._risk_distance
                self._reversal_profit = self._closed_profit
        if self._exit_latched:
            if self._reversal is not None and bar.ts_event - self._reversal_ts > self.config.bar_type.spec.timedelta.value:
                self._reversal = None
            if working or inflight:
                # 部分成交后先撤未成交入场，终结后根据真实仓位提交只减仓订单。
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
            self._clear_exit()

        if positions or working or inflight:
            return
        if side is not None:
            self._submit_entry(price, side)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self.config.use_fixed_fractional and event.realized_pnl is not None:
            self._closed_profit += float(event.realized_pnl)
        if self._reversal is None:
            return
        instrument_id = self.config.instrument_id
        if (
            self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ):
            return
        side = self._reversal
        self._reversal = None
        self._clear_exit()
        self._blocked_direction = 1 if side == OrderSide.BUY else -1
        self._risk_distance = self._reversal_distance
        self._submit_entry(self._last_price, side, self._reversal_profit)

    def _clear_exit(self) -> None:
        self._reversal = None
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

    def on_save(self) -> dict[str, bytes]:
        """保存已实现策略损益，重启后定量继续使用同一风险基数。"""
        return {"closed_profit": repr(self._closed_profit).encode("ascii")}

    def on_load(self, state: dict[str, bytes]) -> None:
        if "closed_profit" in state:
            restored = float(state["closed_profit"])
            if not isfinite(restored):
                raise ValueError("Invalid saved strategy profit")
            self._closed_profit = restored

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if self._exit_latched and order is not None and order.is_reduce_only:
            # 终结的拒单释放平仓门闩，下根按真实剩余仓位重试。
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def _submit_entry(self, price: float, side: OrderSide, source_profit: float | None = None) -> None:
        instrument = self.instrument
        assert instrument is not None
        equity_basis = float(self.config.initial_capital)
        if self.config.use_fixed_fractional:
            # 反手的源数量基于发出信号时的已实现损益。
            equity_basis += self._closed_profit if source_profit is None else source_profit
        risk_budget = equity_basis * self.config.risk_pct / 100
        if risk_budget <= 0 or self._risk_distance <= 0:
            return
        nominal = risk_budget / (1.5 * self._risk_distance) * price
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 源风险预算算出基础币数量，托管定量另行校验当下总敞口。
            equity_budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = nominal / equity_budget if equity_budget > 0 else 1.0
            decision = capital_fraction_decision(
                strategy_size_multiplier=size_multiplier,
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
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
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = ChikouSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._risk_distance = self._reversal_distance = 0.0
        self._closed_profit = self._reversal_profit = 0.0
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
