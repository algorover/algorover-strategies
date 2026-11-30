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


STRATEGY_SLUG = "sto2-stochastic-rsi-for-bitcoin"


class VolatilityGatedStochasticRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 5
    stoch_period: PositiveInt = 7
    smooth_k: PositiveInt = 1
    smooth_d: PositiveInt = 7
    rsi_source: str = 'close'
    roc_period: PositiveInt = 14
    movement_pct: PositiveFloat = 2.0
    stop_pct: PositiveFloat = 2.0
    take_pct: PositiveFloat = 9.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 10000
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.9
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.99


class Signal:
    def __init__(self, config) -> None:
        c = self.config = config
        self.rsi_prices = deque(maxlen=c.rsi_period)
        self.rsi = deque(maxlen=c.stoch_period)
        self.raw_k = deque(maxlen=c.smooth_k)
        self.ks = deque(maxlen=c.smooth_d)
        self.prices = deque(maxlen=c.roc_period+1)
        self.previous_src = self.roc_ema = None
        self.signal_side = 0
        self.opened = {1: None, -1: None}
        self.changed = {1: None, -1: None}
        self.bar_number = 0
        self.position_id = None
        self.armed = None

    def update(self, bar) -> int | None:
        c = self.config
        self.bar_number += 1
        opened, high, low, close = (v.as_double() for v in (bar.open, bar.high, bar.low, bar.close))
        sources = {"open":opened, "high":high, "low":low, "close":close, "hl2":(high+low)/2,
                   "hlc3":(high+low+close)/3, "ohlc4":(opened+high+low+close)/4}
        source = sources[c.rsi_source]
        previous, self.previous_src = self.previous_src, source
        self.prices.append(close)
        if len(self.prices) == self.prices.maxlen and self.prices[0] > 0:
            roc = 100*(close/self.prices[0]-1)
            alpha = 2/(max(1,c.roc_period//2)+1)
            self.roc_ema = roc if self.roc_ema is None else self.roc_ema + alpha*(roc-self.roc_ema)
        if previous is None:
            return None
        self.rsi_prices.append(source-previous)
        if len(self.rsi_prices) < self.rsi_prices.maxlen:
            return None
        gain = sum(max(v,0) for v in self.rsi_prices)
        loss = sum(max(-v,0) for v in self.rsi_prices)
        self.rsi.append(100*gain/(gain+loss) if loss else 100)
        if len(self.rsi) < self.rsi.maxlen:
            return None
        lo, hi = min(self.rsi), max(self.rsi)
        if hi > lo:
            self.raw_k.append(100*(self.rsi[-1]-lo)/(hi-lo))
        if len(self.raw_k) < self.raw_k.maxlen:
            return None
        k = sum(self.raw_k)/len(self.raw_k)
        self.ks.append(k)
        if len(self.ks) < self.ks.maxlen or self.roc_ema is None or abs(self.roc_ema) <= c.movement_pct/2:
            return None
        d = sum(self.ks)/len(self.ks)
        side = 1 if k > d else -1 if k < d else 0
        if side and side != self.signal_side:
            self.signal_side = side
            # 源代码用记录的开盘价是否变化来计时，而非每次方向切换重置。
            if opened != (self.opened[side] or 0.0):
                self.changed[side] = self.bar_number
            self.opened[side] = opened
        return side or None

    def protection_hit(self, position, bar) -> bool:
        side = 1 if position.is_long else -1
        prior = self.armed if self.position_id == position.id else None
        self.position_id = position.id
        if prior is None:
            self.armed = None
        changed = self.changed[side]
        if changed is not None and self.bar_number > changed:
            price = float(position.avg_px_open)
            self.armed = (
                price*(1-side*self.config.stop_pct/100) if self.signal_side == side else None,
                price*(1+side*self.config.take_pct/100),
            )
        if prior is None:
            return False
        stop, take = prior
        high, low = bar.high.as_double(), bar.low.as_double()
        if side > 0:
            return high >= take or (stop is not None and low <= stop)
        return low <= take or (stop is not None and high >= stop)


class VolatilityGatedStochasticRsi(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: VolatilityGatedStochasticRsiConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None or self.instrument.is_inverse:
            self.log.error(f"Linear instrument unavailable: {self.config.instrument_id}")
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
        # 显式全平信号与止损都持续到空仓，以保护尚在撤单中的部分成交。
        if position is not None and (self._stop_hit(position, bar) or target == 0):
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
        if self._signals.protection_hit(position, bar):
            return True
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
