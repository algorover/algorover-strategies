from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    OrderSizingErrorCode,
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


STRATEGY_SLUG = "trendshift-supertrend-adx-regime-adaptive"


class TrendshiftSupertrendAdxRegimeAdaptiveConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    di_period: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    adx_trend: PositiveFloat = 25.0
    adx_chop: PositiveFloat = 20.0
    atr_period: PositiveInt = 10
    tight_factor: PositiveFloat = 1.75
    wide_factor: PositiveFloat = 4.5
    disable_chop: bool = True
    flatten_on_chop: bool = False
    use_trailing: bool = False
    risk_pct: PositiveFloat = 1.0
    use_target: bool = True
    target_r: PositiveFloat = 2.0
    max_hold_bars: int = 0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Average:
    """真实波幅用简单均值播种，之后按 Wilder 递推。"""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value += (value - self.value) / self.length
        return self.value
class Supertrend:
    """Wilder ATR 播种后沿用前一根趋势带。"""

    def __init__(self, config: TrendshiftSupertrendAdxRegimeAdaptiveConfig) -> None:
        self.config = config
        self.tr_seed = deque(maxlen=config.atr_period)
        self.close = self.atr = self.upper = self.lower = self.line = self.direction = None

    def update(self, high: float, low: float, close: float, factor: float) -> None:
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
        upper,lower = mid + factor * self.atr, mid - factor * self.atr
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

class Signal:
    """ADX 状态切换改变超级趋势带，止损距离决定当前权益的有界定量。"""

    def __init__(self, config: TrendshiftSupertrendAdxRegimeAdaptiveConfig) -> None:
        if config.adx_chop >= config.adx_trend:
            raise ValueError("Choppy threshold must be below trending threshold")
        self.config = config
        self.trend = Supertrend(config)
        self.dm_pos = Average(config.di_period)
        self.dm_neg = Average(config.di_period)
        self.di_range = Average(config.di_period)
        self.adx_average = Average(config.adx_smooth)
        self.previous: tuple[float,float,float] | None = None
        self.di_pos = self.di_neg = self.adx = None
        self.regime = "neutral"
        self.is_choppy = False
        self.effective_factor = config.tight_factor
        self.risk_multiplier = 0.0
        self.stop_distance = None
        self.active: tuple[float,float | None] | None = None
        self._position_key = None
        self.held_bars = 0

    def _update_adx(self, high: float, low: float, close: float) -> None:
        previous,self.previous = self.previous,(high,low,close)
        if previous is None:
            return
        tr = max(high-low,abs(high-previous[2]),abs(low-previous[2]))
        up,down = high-previous[0],previous[1]-low
        plus = self.dm_pos.update(up if up>down and up>0 else 0.0)
        minus = self.dm_neg.update(down if down>up and down>0 else 0.0)
        atr = self.di_range.update(tr)
        if atr and plus is not None and minus is not None:
            self.di_pos,self.di_neg = 100*plus/atr,100*minus/atr
        if self.di_pos is not None and self.di_neg is not None:
            denominator = self.di_pos+self.di_neg
            dx = 100*abs(self.di_pos-self.di_neg)/denominator if denominator else 0.0
            self.adx = self.adx_average.update(dx)

    def update(self, bar: Bar) -> int | None:
        high,low,close=(v.as_double() for v in (bar.high,bar.low,bar.close))
        self._update_adx(high,low,close)
        self.is_choppy = self.adx is not None and self.adx < self.config.adx_chop
        if self.adx is not None and self.adx > self.config.adx_trend:
            self.regime = "trending"
        elif self.is_choppy:
            self.regime = "choppy"
        self.effective_factor = self.config.wide_factor if self.regime=="choppy" else self.config.tight_factor
        prior = self.trend.direction
        self.trend.update(high,low,close,self.effective_factor)
        if self.trend.line is None:
            return None
        self.stop_distance = abs(close-self.trend.line)
        self.risk_multiplier = self.config.risk_pct/100 * close/self.stop_distance if self.stop_distance > 0 else 0
        # 原始翻转信号与提交前的权益门禁分别处理。
        if prior is None or self.trend.direction == prior or self.risk_multiplier <= 0:
            return None
        if self.is_choppy and self.config.disable_chop:
            return None
        return self.trend.direction

    def position_exit(self, bar: Bar, position, side: int) -> bool:
        self.held_bars = self.held_bars+1 if position is not None else 0
        return position is not None and (
            (self.config.flatten_on_chop and self.is_choppy)
            or (self.config.max_hold_bars > 0 and self.held_bars >= self.config.max_hold_bars)
        )

    def protection_hit(self, position, bar: Bar) -> bool:
        if not self.config.use_trailing:
            return False
        key=(position.id,position.ts_opened)
        if key != self._position_key:
            self._position_key,self.active=key,None
        side=1 if position.is_long else -1
        active=self.active
        if self.trend.line is not None and self.stop_distance is not None:
            target = float(position.avg_px_open) + side*self.stop_distance*self.config.target_r
            self.active=self.trend.line,target if self.config.use_target else None
        if active is None:
            return False
        stop,target=active
        high,low=bar.high.as_double(),bar.low.as_double()
        if side==1:
            return low<=stop or (target is not None and high>=target)
        return high>=stop or (target is not None and low<=target)


class TrendshiftSupertrendAdxRegimeAdaptive(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: TrendshiftSupertrendAdxRegimeAdaptiveConfig) -> None:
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
        exit_position = self._signals.position_exit(bar, position, side)
        if exit_position:
            target = 0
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
            if self._signals.risk_multiplier > 1.0:
                raise OrderSizingError(
                    OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,
                    "signal risk requires more than full current equity",
                    context={"current_equity": snapshot.current_equity, "signal_risk_fraction": self._signals.risk_multiplier},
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
                strategy_size_multiplier=self._signals.risk_multiplier,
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
