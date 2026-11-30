# 原始逻辑作者：CryptoJoncis。
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import trunc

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

STRATEGY_SLUG = "atr-and-t3-strategy"


class T3BandStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_short: bool
    t3_length: PositiveInt
    t3_factor: float
    exit_percent: float
    slow_atr_length: PositiveInt
    fast_atr_length: PositiveInt
    slow_atr_factor: float
    fast_atr_factor: float
    entry_base_quantity: PositiveFloat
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
class WilderAverage:
    def __init__(self, length: int) -> None:
        self.length = length
        self.count = 0
        self.seed = 0.0
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        """用首个完整窗口作种子，随后以 1/窗口长度递推。"""
        if self.value is None:
            self.count += 1
            self.seed += sample
            if self.count == self.length:
                self.value = self.seed / self.length
        else:
            self.value += (sample - self.value) / self.length
        return self.value



class AtrTrendBand:
    def __init__(self, length: int, factor: float) -> None:
        self.atr = WilderAverage(length)
        self.factor = factor
        self.upper: float | None = None
        self.lower: float | None = None
        self.trend = 1

    def update(self, midpoint: float, true_range: float, close: float, previous: float | None) -> float | None:
        """按前一根的两条轨道更新方向，再返回本根有效轨道。"""
        atr = self.atr.update(true_range)
        if atr is None:
            return None
        lower = midpoint-self.factor*atr
        upper = midpoint+self.factor*atr
        if previous is not None and self.lower is not None and previous>self.lower:
            lower = max(lower,self.lower)
        if previous is not None and self.upper is not None and previous<self.upper:
            upper = min(upper,self.upper)
        if self.upper is not None and close>self.upper:
            self.trend = 1
        elif self.lower is not None and close<self.lower:
            self.trend = -1
        self.lower,self.upper = lower,upper
        return lower if self.trend>0 else upper


class T3BandSignal:
    def __init__(self, settings: T3BandStrategyConfig) -> None:
        self.settings = settings
        self.previous_close: float | None = None
        self.t3_emas = tuple(Ema(settings.t3_length) for _ in range(6))
        factor = settings.t3_factor
        self.weights = ((1+factor)**3,-3*factor*(1+factor)**2,3*factor**2*(1+factor),-factor**3)
        self.slow = AtrTrendBand(settings.slow_atr_length,settings.slow_atr_factor)
        self.fast = AtrTrendBand(settings.fast_atr_length,settings.fast_atr_factor)
        self.t3: float | None = None
        # 旧版两个整型操作数相除截断。显式保留该口径，不把默认整数 5 当作浮点 5.0。
        self.offset = trunc(settings.exit_percent/100)

    def update(self, high: float, low: float, close: float) -> tuple[int,bool,bool]:
        """返回（开仓方向，平多，平空）。开仓用收盘，退出用高低中点。"""
        value = close
        for average in self.t3_emas:
            value = average.update(value)
        self.t3 = sum(weight*average.value for weight,average in zip(self.weights,self.t3_emas[2:]))
        previous = self.previous_close
        self.previous_close = close
        true_range = high-low if previous is None else max(high-low,abs(high-previous),abs(low-previous))
        midpoint = (high+low)/2
        fast = self.fast.update(midpoint,true_range,close,previous)
        slow = self.slow.update(midpoint,true_range,close,previous)
        direction = 0
        if fast is not None and slow is not None:
            long = close>max(fast,slow,self.t3)
            short = self.settings.allow_short and close<min(fast,slow,self.t3)
            direction = int(long)-int(short)
        return direction,midpoint<self.t3*(1-self.offset),self.settings.allow_short and midpoint>self.t3*(1+self.offset)


class T3BandStrategy(Strategy):
    def __init__(self, config: T3BandStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not float(config.exit_percent).is_integer():
            raise ValueError("exit_percent must be an integer input")
        factors = (config.t3_factor,config.fast_atr_factor,config.slow_atr_factor)
        if any(not isfinite(value) for value in factors) or config.t3_factor < .01 or min(factors[1:]) < 1:
            raise ValueError("ATR and T3 factors are below their minimums")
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
        direction, close_long, close_short = self._signal.update(float(bar.high), float(bar.low), price)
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

    def _submit_entry(self, price: float, side: OrderSide) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 原始定量为固定基础资产单位。将其折成共享函数的名义额倍率，
            # 超过当前权益上限时由共享定量拒绝，保留原单位而不静默截断。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = (
                float(self.config.entry_base_quantity) * price / budget if budget > 0 else 1.0
            )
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
        self._signal = T3BandSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
