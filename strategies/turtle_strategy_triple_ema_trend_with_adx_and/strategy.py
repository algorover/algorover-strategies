# Original logic by cyatophilum, MPL-2.0.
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


STRATEGY_SLUG = "turtle-strategy-triple-ema-trend-with-adx-and"


class TurtleStrategyTripleEmaTrendWithAdxAndConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 43.0
    fast_period: PositiveInt = 30
    mid_period: PositiveInt = 46
    slow_period: PositiveInt = 80
    atr_period: PositiveInt = 14
    stop_atr_factor: PositiveFloat = 1.8
    take_atr_factor: PositiveFloat = 3.3
    enable_longs: bool = True
    enable_shorts: bool = False
    start_ms: PositiveInt = 1609448400000
    end_ms: PositiveInt = 1910725200000
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.05
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.1


class Wilder:
    """按非空样本播种并递推。"""

    def __init__(self, period: int) -> None:
        self.seed = deque(maxlen=period)
        self.value = None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self.seed.append(sample)
            if len(self.seed) == self.seed.maxlen:
                self.value = sum(self.seed) / len(self.seed)
        else:
            self.value += (sample - self.value) / self.seed.maxlen
        return self.value


class Signal:
    """虚拟仓位锁在方向开关前更新，实际保护单另行保留。"""

    def __init__(self, config: TurtleStrategyTripleEmaTrendWithAdxAndConfig) -> None:
        self.config = config
        self.tr = Wilder(config.adx_period)
        self.plus = Wilder(config.adx_period)
        self.minus = Wilder(config.adx_period)
        self.adx = Wilder(config.adx_period)
        self.atr = Wilder(config.atr_period)
        self.previous = None
        self.plus_di = self.minus_di = None
        self.averages = [None,None,None]
        self.virtual_side = 0
        self.virtual_levels = None
        self.prior_ohlc = None
        self.brackets = {}
        self.prior_brackets = {}

    def _update_adx(self, hi: float, lo: float, close: float) -> float | None:
        previous, self.previous = self.previous, (hi, lo, close)
        if previous is None:
            return None
        previous_high, previous_low, previous_close = previous
        up, down = hi - previous_high, previous_low - lo
        tr = self.tr.update(max(hi-lo, abs(hi-previous_close), abs(lo-previous_close)))
        plus = self.plus.update(up if up > down and up > 0 else 0.0)
        minus = self.minus.update(down if down > up and down > 0 else 0.0)
        # fixnan 保留最后有效的 DI，开头没有有效值时仍等待。
        if tr and plus is not None and minus is not None:
            self.plus_di, self.minus_di = 100 * plus / tr, 100 * minus / tr
        if self.plus_di is None or self.minus_di is None:
            return None
        return self.adx.update(100 * abs(self.plus_di - self.minus_di) / (self.plus_di + self.minus_di or 1))

    def update(self, bar: Bar) -> int | None:
        c = self.config
        hi,lo,close = (v.as_double() for v in (bar.high,bar.low,bar.close))
        previous_close = self.previous[2] if self.previous is not None else None
        adx = self._update_adx(hi,lo,close)
        atr = self.atr.update(hi-lo if previous_close is None else max(hi-lo,abs(hi-previous_close),abs(lo-previous_close)))
        for i,period in enumerate((c.fast_period,c.mid_period,c.slow_period)):
            previous = self.averages[i]
            self.averages[i] = close if previous is None else previous + 2*(close-previous)/(period+1)
        fast,mid,slow = self.averages
        prior, self.prior_ohlc = self.prior_ohlc, (hi,lo)
        self.prior_brackets = self.brackets.copy()
        if self.virtual_side:
            if self.virtual_levels is not None and prior is not None:
                stop, take = self.virtual_levels
                prev_hi, prev_lo = prior
                if self.virtual_side == 1:
                    touched = prev_hi <= take < hi or prev_lo >= stop > lo
                else:
                    touched = prev_lo >= take > lo or prev_hi <= stop < hi
                if touched:
                    self.virtual_side = 0
            return None
        if adx is None or adx <= c.adx_threshold:
            return None
        if close > fast > mid > slow:
            side = 1
        elif close < fast < mid < slow:
            side = -1
        else:
            return None
        self.virtual_side = side
        self.virtual_levels = None if atr is None else (
            close - side * c.stop_atr_factor * atr, close + side * c.take_atr_factor * atr,
        )
        if (side == 1 and not c.enable_longs) or (side == -1 and not c.enable_shorts):
            return None
        opened_ms = bar.ts_event // 1_000_000 - int(bar.bar_type.spec.timedelta.total_seconds() * 1000)
        if not c.start_ms < opened_ms < c.end_ms:
            return None
        if self.virtual_levels is not None:
            self.brackets[side] = bar.ts_event, self.virtual_levels
        return side

    def protection_hit(self, position, bar: Bar) -> bool:
        side = 1 if position.is_long else -1
        order = self.prior_brackets.get(side)
        if order is None:
            return False
        _, (stop, take) = order
        lo, hi = bar.low.as_double(), bar.high.as_double()
        return (lo <= stop or hi >= take) if side == 1 else (hi >= stop or lo <= take)


class TurtleStrategyTripleEmaTrendWithAdxAnd(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: TurtleStrategyTripleEmaTrendWithAdxAndConfig) -> None:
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
