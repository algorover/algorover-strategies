# 原逻辑作者 JS_TechTrading，MPL-2.0。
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


STRATEGY_SLUG = "js-techtrading-supertrend-strategy-basic-version"


class JsTechtradingSupertrendStrategyBasicVersionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_mode: str = 'pullback'
    trade_side: str = 'both'
    atr_period: PositiveInt = 10
    atr_factor: PositiveFloat = 3.0
    use_ema: bool = True
    ema_source: str = 'close'
    ema_period: PositiveInt = 200
    use_rsi: bool = True
    rsi_source: str = 'close'
    rsi_period: PositiveInt = 14
    rsi_buy: PositiveFloat = 50.0
    rsi_sell: PositiveFloat = 50.0
    source_stop_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 50
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.03


class Signal:
    """超级趋势带、滞后一根的回撤交叉及成交均价保护。"""

    SOURCES = ("open","high","low","close","hl2","hlc3","ohlc4")

    def __init__(self, config: JsTechtradingSupertrendStrategyBasicVersionConfig) -> None:
        if config.entry_mode not in ("pullback","simple") or config.trade_side not in ("both","long","short"):
            raise ValueError("Invalid direction or mode")
        if config.ema_source not in self.SOURCES or config.rsi_source not in self.SOURCES:
            raise ValueError("Invalid EMA or RSI price source")
        if not 0 < config.source_stop_pct < 100 or not 0 < config.take_profit_pct < 100:
            raise ValueError("Source protection percentages must be below 100")
        self.config = config
        self.tr_seed = deque(maxlen=config.atr_period)
        self.prior = deque(maxlen=2)
        self.close = self.atr = self.upper = self.lower = self.line = self.ema = self.rsi = None
        self.direction = None
        self.rsi_seed = deque(maxlen=config.rsi_period)
        self.rsi_prev = self.rsi_gain = self.rsi_loss = None
        self._position_key = None
        self.exit_sides: set[int] = set()

    def _update_trend(self, high: float, low: float, close: float) -> None:
        previous_close, self.close = self.close, close
        tr = high-low if previous_close is None else max(high-low, abs(high-previous_close), abs(low-previous_close))
        n = self.config.atr_period
        if self.atr is None:
            self.tr_seed.append(tr)
            if len(self.tr_seed) < n:
                return
            self.atr = sum(self.tr_seed) / n
        else:
            self.atr += (tr - self.atr) / n
        mid = (high + low) / 2
        upper,lower = mid + self.config.atr_factor * self.atr, mid - self.config.atr_factor * self.atr
        previous_upper,previous_lower = self.upper,self.lower
        if previous_upper is None or previous_lower is None:
            self.upper,self.lower,self.direction = upper,lower,-1
        else:
            self.upper = upper if upper < previous_upper or previous_close > previous_upper else previous_upper
            self.lower = lower if lower > previous_lower or previous_close < previous_lower else previous_lower
            if self.line == previous_upper:
                self.direction = 1 if close > self.upper else -1
            else:
                self.direction = -1 if close < self.lower else 1
        self.line = self.lower if self.direction == 1 else self.upper

    def _update_rsi(self, value: float) -> None:
        previous,self.rsi_prev = self.rsi_prev,value
        if previous is None:
            return
        gain,loss = max(value-previous,0.0),max(previous-value,0.0)
        n = self.config.rsi_period
        if self.rsi_gain is None:
            self.rsi_seed.append((gain,loss))
            if len(self.rsi_seed) < n:
                return
            self.rsi_gain = sum(g for g,_ in self.rsi_seed) / n
            self.rsi_loss = sum(l for _,l in self.rsi_seed) / n
        else:
            self.rsi_gain += (gain-self.rsi_gain) / n
            self.rsi_loss += (loss-self.rsi_loss) / n
        self.rsi = 100.0 if self.rsi_loss == 0 else 100.0 - 100.0 / (1 + self.rsi_gain/self.rsi_loss)

    def update(self, bar: Bar) -> int | None:
        op,hi,lo,cl = (v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
        prices = dict(zip(self.SOURCES,(op,hi,lo,cl,(hi+lo)/2,(hi+lo+cl)/3,(op+hi+lo+cl)/4),strict=True))
        ema_input = prices[self.config.ema_source]
        alpha = 2 / (self.config.ema_period + 1)
        self.ema = ema_input if self.ema is None else self.ema + alpha*(ema_input-self.ema)
        self._update_rsi(prices[self.config.rsi_source])
        previous_dir, previous_line = self.direction, self.line
        self._update_trend(hi,lo,cl)
        prior = tuple(self.prior)
        self.prior.append((hi,lo))
        if self.direction is None or previous_dir is None:
            return None
        side = self.direction
        if self.config.trade_side == ("short" if side == 1 else "long"):
            return None
        if self.config.use_ema and side*(cl-self.ema) <= 0:
            return None
        if self.config.use_rsi:
            if self.rsi is None or (self.rsi < self.config.rsi_buy if side == 1 else self.rsi > self.config.rsi_sell):
                return None
        if self.config.entry_mode == "simple":
            return side if previous_dir != side else None
        if previous_dir != side or len(prior) < 2:
            return None
        older,previous = prior
        if side == 1 and older[1] >= previous_line and previous[1] < self.line and hi > previous[0]:
            return 1
        if side == -1 and older[0] <= previous_line and previous[0] > self.line and lo < previous[1]:
            return -1
        return None

    def protection_hit(self, position, bar: Bar) -> bool:
        key = (position.id, position.ts_opened)
        if key != self._position_key:
            # 源保护单在首次看到持仓的收盘才提交，从下一根开始可成交。
            self._position_key = key
            return False
        entry = float(position.avg_px_open)
        high,low = bar.high.as_double(),bar.low.as_double()
        sl,tp = self.config.source_stop_pct,self.config.take_profit_pct
        if position.is_long:
            return low*100 <= entry*(100-sl) or high*100 >= entry*(100+tp)
        return high*100 >= entry*(100+sl) or low*100 <= entry*(100-tp)


class JsTechtradingSupertrendStrategyBasicVersion(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: JsTechtradingSupertrendStrategyBasicVersionConfig) -> None:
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
        if side != 0:
            target = 0 if side in self._signals.exit_sides else None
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
