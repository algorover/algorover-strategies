from __future__ import annotations

import json
from collections import deque
from datetime import date
from math import comb, cos, tau, sqrt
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
from nautilus_trader.model.enums import OrderSide, bar_aggregation_to_str
from nautilus_trader.model.identifiers import InstrumentId, PositionId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tradleware-gaussian-channel-stochrsi-btc"


class GaussianExtremeRsiLowerBandLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    poles: PositiveInt = 4
    period: PositiveInt = 144
    tr_multiplier: float = 1.414
    source: str = 'hlc3'
    reduced_lag: bool = False
    fast_response: bool = False
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    stoch_high: float = 80.0
    stoch_low: float = 15.0
    bullish_candle: bool = False
    buffer_pct: float = 0.0
    use_stop: bool = True
    start_date: str = '2018-01-01'
    end_date: str = '2099-12-31'
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 10000
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1


class Wilder:
    def __init__(self,n:int) -> None:
        self.seed=deque(maxlen=n)
        self.value=None

    def update(self,value:float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed)==self.seed.maxlen:
                self.value=sum(self.seed)/len(self.seed)
        else:
            self.value+=(value-self.value)/self.seed.maxlen
        return self.value


class Rsi:
    def __init__(self,period:int) -> None:
        self.gain,self.loss=Wilder(period),Wilder(period)
        self.previous=None

    def update(self,value:float) -> float | None:
        previous,self.previous=self.previous,value
        if previous is None:
            return None
        gain=self.gain.update(max(value-previous,0))
        loss=self.loss.update(max(previous-value,0))
        if gain is None or loss is None:
            return None
        return 100*gain/(gain+loss) if loss else 100.0
class Sma:
    def __init__(self, length: int) -> None:
        self.values = deque(maxlen=length)

    def update(self, value: float | None) -> float | None:
        if value is not None:
            self.values.append(value)
        if len(self.values) == self.values.maxlen:
            return sum(self.values) / len(self.values)
        return None
def price_source(bar, source: str) -> float:
    o,h,l,p=(v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
    return {"open":o,"high":h,"low":l,"close":p,"hl2":(h+l)/2,"hlc3":(h+l+p)/3,"ohlc4":(o+h+l+p)/4}[source]




class Gaussian:
    def __init__(self, alpha: float, poles: int) -> None:
        self.alpha = alpha
        self.poles = poles
        self.history = deque([0.0] * poles, maxlen=poles)
        self.first = 0.0
        decay = 1-alpha
        self.weights = [(-1)**(k+1)*comb(poles,k)*decay**k for k in range(1,poles+1)]

    def update(self, value: float) -> tuple[float, float]:
        # 二项式系数对应原来的 1 至 9 阶递归，未初始化的历史值为 0。
        output = self.alpha**self.poles * value + sum(w*x for w,x in zip(self.weights,self.history,strict=True))
        self.history.appendleft(output)
        self.first = self.alpha*value + (1-self.alpha)*self.first
        return output,self.first


class Signal:
    def __init__(self, config) -> None:
        self.config = config
        if not 1 <= config.poles <= 9 or config.period < 2:
            raise ValueError("The filter requires 1–9 poles and a period of at least 2")
        beta = (1-cos(tau/config.period))/(1.414**(2/config.poles)-1)
        alpha = sqrt(beta*beta+2*beta)-beta
        self.price_filter, self.range_filter = Gaussian(alpha,config.poles),Gaussian(alpha,config.poles)
        self.rsi = Rsi(config.rsi_length)
        self.rsi_window = deque(maxlen=config.stoch_length)
        self.k = Sma(config.smooth_k)
        self.source_history = deque(maxlen=(config.period-1)//(2*config.poles)+1)
        self.previous_close = self.previous_filter = None
        self.stop = self.prior_stop = None
        self.side = 0
        self.start = (date.fromisoformat(config.start_date)-date(1970,1,1)).days
        self.end = (date.fromisoformat(config.end_date)-date(1970,1,1)).days

    def observe_position(self, side: int) -> None:
        self.side = side

    def _stochastic(self, close: float) -> float | None:
        rsi = self.rsi.update(close)
        if rsi is not None:
            self.rsi_window.append(rsi)
        if len(self.rsi_window) < self.rsi_window.maxlen:
            return None
        low, high = min(self.rsi_window), max(self.rsi_window)
        return self.k.update(100*(rsi-low)/(high-low)) if high > low and rsi is not None else None

    def update(self, bar, historical=False) -> int | None:
        c = self.config
        open_, high, low, close = (value.as_double() for value in (bar.open,bar.high,bar.low,bar.close))
        prior, self.previous_close = self.previous_close, close
        true_range = high-low if prior is None else max(high-low, abs(high-prior), abs(low-prior))
        source = price_source(bar,c.source)
        self.source_history.append((source,true_range))
        if c.reduced_lag:
            if len(self.source_history) < self.source_history.maxlen:
                source = true_range = 0.0
            else:
                earlier_price, earlier_range = self.source_history[0]
                source,true_range = 2*source-earlier_price,2*true_range-earlier_range
        basis, first = self.price_filter.update(source)
        spread, first_range = self.range_filter.update(true_range)
        if c.fast_response:
            basis, spread = (basis+first)/2, (spread+first_range)/2
        upper, lower = basis+spread*c.tr_multiplier, basis-spread*c.tr_multiplier
        prior_basis, self.previous_filter = self.previous_filter, basis
        k = self._stochastic(close)
        if historical:
            return None
        self.prior_stop,self.stop = self.stop, lower if c.use_stop and self.side > 0 else None
        source_day = bar.ts_event//86_400_000_000_000 - 1
        if not self.start <= source_day <= self.end:
            return None
        if self.side > 0 and (close < upper or prior_basis is not None and basis < prior_basis):
            return 0
        if (self.side == 0 and prior_basis is not None and basis > prior_basis and k is not None
                and (k > c.stoch_high or k < c.stoch_low) and close > upper*(1+c.buffer_pct/100)
                and (not c.bullish_candle or close > open_)):
            return 1
        return None

    def protection_hit(self, position, bar) -> bool:
        # 下轨保护独立于日期门禁，从上一根结束时挂出的价位判断触碰。
        return self.prior_stop is not None and bar.low.as_double() <= self.prior_stop

    def save(self) -> dict[str, bytes]:
        return {"lower_stop":json.dumps(self.stop).encode()}

    def load(self, state: dict[str,bytes]) -> None:
        self.stop=json.loads(state.get("lower_stop",b"null"))


class GaussianExtremeRsiLowerBandLong(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: GaussianExtremeRsiLowerBandLongConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        bar_spec = config.bar_type.spec
        if (bar_spec.step, bar_aggregation_to_str(bar_spec.aggregation)) not in ((1, 'DAY'),):
            raise ValueError('Unsupported signal interval')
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

    def _signal(self, bar: Bar, historical: bool = False) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar, historical=historical)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data, historical=True)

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
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        self._signals.observe_position(side)
        target = self._signal(bar)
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

    def on_save(self) -> dict[str, bytes]:
        return self._signals.save()

    def on_load(self, state: dict[str, bytes]) -> None:
        self._signals.load(state)
