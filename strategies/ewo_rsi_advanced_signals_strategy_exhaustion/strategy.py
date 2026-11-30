# 原逻辑作者 Pridarasx，MPL-2.0。
from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId, PositionId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ewo-rsi-advanced-signals-strategy-exhaustion"


class EwoRsiAdvancedSignalsStrategyExhaustionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ewo_fast: PositiveInt = 5
    ewo_slow: PositiveInt = 34
    rsi_period: PositiveInt = 14
    mfi_period: PositiveInt = 14
    volume_period: PositiveInt = 20
    breakout_period: PositiveInt = 10
    rsi_oversold: PositiveFloat = 30
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.8


class Signal:
    """用超卖记忆或突破放行多头，并对同向信号去重。"""

    def __init__(self, config: EwoRsiAdvancedSignalsStrategyExhaustionConfig) -> None:
        self.config = config
        self._fast = deque(maxlen=config.ewo_fast)
        self._slow = deque(maxlen=config.ewo_slow)
        self._highs = deque(maxlen=config.breakout_period)
        self._volumes = deque(maxlen=config.volume_period)
        self._flows = deque(maxlen=config.mfi_period)
        self._changes = deque(maxlen=config.rsi_period)
        self._close: float | None = None
        self._typical: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self.ewo: float | None = None
        self.rsi: float | None = None
        self.mfi: float | None = None
        self.volume_ok = False
        self.oversold = False
        self.last_signal = 0

    def _update_rsi(self, close: float) -> None:
        previous, self._close = self._close, close
        if previous is None:
            return
        delta = close - previous
        gain, loss = max(delta, 0.0), max(-delta, 0.0)
        period = self.config.rsi_period
        if self._avg_gain is None or self._avg_loss is None:
            self._changes.append((gain, loss))
            if len(self._changes) < period:
                return
            self._avg_gain = sum(pair[0] for pair in self._changes) / period
            self._avg_loss = sum(pair[1] for pair in self._changes) / period
        else:
            self._avg_gain += (gain - self._avg_gain) / period
            self._avg_loss += (loss - self._avg_loss) / period
        self.rsi = 100.0 if self._avg_loss == 0.0 else 100.0 - 100.0 / (1.0 + self._avg_gain / self._avg_loss)

    def _update_mfi(self, typical: float, volume: float) -> None:
        previous, self._typical = self._typical, typical
        if previous is None:
            return
        flow = typical * volume
        self._flows.append((flow if typical > previous else 0.0, flow if typical < previous else 0.0))
        if len(self._flows) < self.config.mfi_period:
            return
        positive = sum(pair[0] for pair in self._flows)
        negative = sum(pair[1] for pair in self._flows)
        total = positive + negative
        self.mfi = 100.0 * positive / total if total > 0 else None

    def update(self, bar: Bar) -> int | None:
        high, low, close, volume = (value.as_double() for value in (bar.high, bar.low, bar.close, bar.volume))
        previous_ewo, previous_rsi = self.ewo, self.rsi
        median = (high + low) / 2.0
        self._fast.append(median)
        self._slow.append(median)
        if len(self._fast) == self.config.ewo_fast and len(self._slow) == self.config.ewo_slow:
            self.ewo = sum(self._fast) / len(self._fast) - sum(self._slow) / len(self._slow)
        breakout = bool(self._highs) and close > max(self._highs)
        self._highs.append(high)
        self._volumes.append(volume)
        self.volume_ok = len(self._volumes) == self.config.volume_period and volume > 0.8 * sum(
            self._volumes,
        ) / len(self._volumes)
        self._update_rsi(close)
        self._update_mfi((high + low + close) / 3.0, volume)
        if self.rsi is not None and self.rsi < self.config.rsi_oversold:
            self.oversold = True
        if (
            not self.volume_ok or self.rsi is None or previous_rsi is None
            or self.ewo is None or previous_ewo is None or self.mfi is None
        ):
            return None

        if previous_rsi <= 40 < self.rsi and self.mfi > 30 and self.ewo > previous_ewo and (breakout or self.oversold):
            # 超卖记忆在原始买入条件满足时清除，即使同向信号被去重。
            self.oversold = False
            if self.last_signal != 1:
                self.last_signal = 1
                return 1
        if previous_rsi >= 60 > self.rsi and self.mfi < 70 and self.ewo < previous_ewo:
            if self.last_signal != -1:
                self.last_signal = -1
                return -1
        return None


class EwoRsiAdvancedSignalsStrategyExhaustion(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: EwoRsiAdvancedSignalsStrategyExhaustionConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _signal(self, bar: Bar) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data)

    def _positions(self):
        return self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)

    def _working(self):
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return [order for order in (*orders, *inflight) if not order.is_closed]

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if bar.ts_event <= self._last_bar_ns:
            return
        target = self._signal(bar)
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        if target != self._rejected_target:
            self._rejected_target = None
        # 反手指令只在产生它的这根 K 线有效。
        self._deferred_entry = None
        if position is not None and self._stop_hit(position, bar):
            self._exit_latched = True

        orders = self._working()
        if self._opening is not None and not self._opening.is_closed:
            orders.append(self._opening)
        if orders:
            # 开仓市价单跨过一根完整 K 线仍未终结时尝试撤单，确认前继续计入预留。
            opening_orders = {order.client_order_id: order for order in orders if not order.is_reduce_only}
            for order in opening_orders.values():
                if not order.is_pending_cancel and order.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(order.client_order_id)
                    self.cancel_order(order)
            # 即使撤单尚未确认，也立即保护已成交的实际仓位；仅减仓单不重复提交。
            if self._exit_latched and position is not None and not any(order.is_reduce_only for order in orders):
                self.close_position(position, reduce_only=True)
            return
        self._cancel_requested.clear()
        if self._exit_latched:
            if position is not None:
                self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
        if target is None or target == side:
            return
        if position is not None:
            if target:
                self._deferred_entry = (position.id, target, price)
            self.close_position(position, reduce_only=True)
        elif target:
            self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        if self._positions() or self._working() or self._exit_latched:
            return
        position_id, target, price = self._deferred_entry
        if event.position_id != position_id:
            return
        self._deferred_entry = None
        self._enter(target, price)

    def _stop_hit(self, position, bar: Bar) -> bool:
        # 保护按实际成交均价重建，进程重启后也可计算。
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        pct = self.config.stop_loss_pct
        if position.is_long:
            return bar.low.as_double() * 100 <= entry * (100 - pct)
        return bar.high.as_double() * 100 >= entry * (100 + pct)

    def _enter(self, target: int, price: float) -> None:
        if self._rejected_target == target:
            return
        quantity = self._qty(price)
        if quantity is None:
            self._rejected_target = target
            return
        self._opening_target = target
        self._opening = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(self._opening)

    def on_order_denied(self, event) -> None:
        if self._opening is not None and event.client_order_id == self._opening.client_order_id:
            self._rejected_target = self._opening_target

    def on_order_rejected(self, event) -> None:
        self.on_order_denied(event)

    def _qty(self, price: float):
        # 风控使用账户当前权益、实际持仓和未终结开仓订单的预留。
        instrument = self.instrument
        assert instrument is not None
        c = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [c.instrument_id], fallback_price=price,
            )
            multiplier = float(instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(c.instrument_id), error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(c.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals = Signal(self.config)
        self._last_bar_ns = -1
        self._deferred_entry: tuple[PositionId, int, float] | None = None
        self._opening = None
        self._opening_target: int | None = None
        self._rejected_target: int | None = None
        self._cancel_requested = set()
        self._exit_latched = False
