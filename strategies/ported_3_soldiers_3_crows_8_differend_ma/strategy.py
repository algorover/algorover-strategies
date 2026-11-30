from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import sqrt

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

STRATEGY_SLUG = "ported-3-soldiers-3-crows-8-differend-ma"


class SoldiersCrowsMaFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_type: str
    slow_type: str
    fast_length: PositiveInt
    slow_length: PositiveInt
    price_source: str
    use_cooldown: bool
    cooldown_bars: PositiveInt
    entry_cash: float
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2 / (length + 1)
        self.value: float | None = None

    def update(self, sample: float) -> float:
        """以第一个有效输入初始化，随后递推指数平均。"""
        if self.value is None:
            self.value = sample
        else:
            self.value += self.alpha * (sample - self.value)
        return self.value
class Wma:
    def __init__(self, length: int) -> None:
        self._window: deque[float] = deque(maxlen=length)
        self._weight = length * (length + 1) / 2

    def update(self, price: float) -> float | None:
        self._window.append(price)
        if len(self._window) < self._window.maxlen:
            return None
        return sum(i * value for i, value in enumerate(self._window, 1)) / self._weight


class Sma:
    def __init__(self, length: int) -> None:
        self._samples: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._samples.append(value)
        return sum(self._samples) / len(self._samples) if len(self._samples) == self._samples.maxlen else None



class MovingAverageFilter:
    """按来源选定一种均线，在相同输入流中更新。"""

    def __init__(self, kind: str, length: int) -> None:
        self._kind,self._length=kind,length
        self._ema=Ema(length)
        self._double=Ema(length)
        self._sma=Sma(length)
        self._full=Wma(length)
        self._half=Wma(max(1,length//2))
        self._hull=Wma(max(1,int(sqrt(length)+.5)))
        self._lag: deque[float]=deque(maxlen=(length-1)//2+1)
        self._changes: deque[float]=deque(maxlen=9)
        self._previous: float | None=None
        self._var=0.0
        self._rma: float | None=None

    def update(self, value: float) -> float | None:
        match self._kind:
            case "SMA":
                return self._sma.update(value)
            case "EMA":
                return self._ema.update(value)
            case "WMA":
                return self._full.update(value)
            case "DEMA":
                first=self._ema.update(value)
                return 2*first-self._double.update(first)
            case "HMA":
                short,long=self._half.update(value),self._full.update(value)
                return self._hull.update(2*short-long) if short is not None and long is not None else None
            case "VAR":
                previous,self._previous=self._previous,value
                self._changes.append(value-previous if previous is not None else 0.0)
                absolute=sum(abs(change) for change in self._changes)
                cmo=abs(sum(self._changes))/absolute if len(self._changes)==9 and absolute else 0
                self._var+=self._ema.alpha*cmo*(value-self._var)
                return self._var
            case "ZLEMA":
                self._lag.append(value)
                old=self._lag[0] if len(self._lag)==self._lag.maxlen else 0
                return self._ema.update(2*value-old)
            case "RMA":
                if self._rma is None:
                    self._rma=self._sma.update(value)
                else:
                    self._rma+=(value-self._rma)/self._length
                return self._rma
        raise ValueError("Unsupported moving average")


class SoldiersCrowsSignal:
    """三实体形态与两条均线确认，分方向记录最近一次发信号的根。"""

    def __init__(self, config: SoldiersCrowsMaFlipConfig) -> None:
        self._config=config
        self._fast=MovingAverageFilter(config.fast_type,config.fast_length)
        self._slow=MovingAverageFilter(config.slow_type,config.slow_length)
        self._candles: deque[tuple[float,float]]=deque(maxlen=3)
        self._index=-1
        self._last_buy=self._last_sell=0

    def update(self, price: float, opening: float, high: float, low: float) -> tuple[int,bool,bool]:
        self._index+=1
        values={"open":opening,"high":high,"low":low,"close":price,"hl2":(high+low)/2,
                "hlc3":(high+low+price)/3,"ohlc4":(opening+high+low+price)/4}
        value=values[self._config.price_source]
        fast,slow=self._fast.update(value),self._slow.update(value)
        self._candles.append((opening,price))
        if len(self._candles)<3 or fast is None or slow is None:
            return 0,False,False
        (o0,c0),(o1,c1),(o2,c2)=self._candles
        soldiers=c0>o0 and c1>o1 and c2>o2 and o1<=c0<c1 and o2<=c1<c2
        crows=c0<o0 and c1<o1 and c2<o2 and o1>=c0>c1 and o2>=c1>c2
        can_buy=not self._config.use_cooldown or self._index-self._last_buy>self._config.cooldown_bars
        can_sell=not self._config.use_cooldown or self._index-self._last_sell>self._config.cooldown_bars
        if soldiers and price>max(fast,slow) and can_buy:
            self._last_buy=self._index
            return 1,False,False
        if crows and price<min(fast,slow) and can_sell:
            self._last_sell=self._index
            return -1,False,False
        return 0,False,False


class SoldiersCrowsMaFlip(Strategy):
    def __init__(self, config: SoldiersCrowsMaFlipConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        allowed={"SMA","EMA","WMA","DEMA","HMA","VAR","ZLEMA","RMA"}
        if config.fast_type not in allowed or config.slow_type not in allowed:
            raise ValueError("Unknown source moving average")
        if config.price_source not in {"open","high","low","close","hl2","hlc3","ohlc4"}:
            raise ValueError("Unknown chart input")
        if not isfinite(config.entry_cash) or config.entry_cash<=0:
            raise ValueError("Entry cash must be positive and finite")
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
        direction, close_long, close_short = self._signal.update(price, float(bar.open), float(bar.high), float(bar.low))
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
        if positions and not self._exit_latched:
            position = positions[0]
            long_position = position.side == PositionSide.LONG
            opposing = side == (OrderSide.SELL if long_position else OrderSide.BUY)
            exit_signal = close_long if long_position else close_short
            if opposing or exit_signal:
                self._exit_latched = True
                self._reversal = side if opposing else None
                self._reversal_ts = bar.ts_event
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
            self._blocked_direction = direction
            self._submit_entry(price, side)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._reversal is None:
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
        self._submit_entry(self._last_price, side)

    def _clear_exit(self) -> None:
        self._reversal = None
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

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

    def _submit_entry(self, price: float, side: OrderSide) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 固定现金目标经托管定量折为当前权益预算的倍率。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = float(self.config.entry_cash) / budget if budget > 0 else 1.0
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=size_multiplier,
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
        self._signal = SoldiersCrowsSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
