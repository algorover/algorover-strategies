from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import floor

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

STRATEGY_SLUG = "santanu-strategy"


class RegimeSupertrendConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt
    atr_factor: float
    use_atr_filter: bool
    range_atr_length: PositiveInt
    range_average_length: PositiveInt
    range_average_type: str
    use_adx_filter: bool
    adx_length: PositiveInt
    di_length: PositiveInt
    adx_limit: float
    regime_length: PositiveInt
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
class SupertrendLine:
    """跟踪 Wilder ATR 和前根最终上下带。"""

    def __init__(self, config: RegimeSupertrendConfig) -> None:
        self._length = config.atr_length
        self._factor = config.atr_factor
        self._seed: list[float] = []
        self._atr: float | None = None
        self._prior_close: float | None = None
        self._upper: float | None = None
        self._lower: float | None = None
        self.line: float | None = None
        self.direction = 1

    def update(self, price: float, high: float, low: float) -> int | None:
        previous_close = self._prior_close
        self._prior_close = price
        tr = high - low if previous_close is None else max(high - low, high - previous_close, previous_close - low)
        if self._atr is None:
            self._seed.append(tr)
            if len(self._seed) < self._length:
                return None
            self._atr = sum(self._seed) / self._length
            self._seed.clear()
        else:
            self._atr += (tr - self._atr) / self._length

        mid = (high + low) / 2
        distance = self._factor * self._atr
        upper, lower = mid + distance, mid - distance
        previous_line = self.line
        if previous_line is not None:
            if upper >= self._upper and previous_close <= self._upper:
                upper = self._upper
            if lower <= self._lower and previous_close >= self._lower:
                lower = self._lower
            if previous_line == self._upper:
                self.direction = -1 if price > upper else 1
            else:
                self.direction = 1 if price < lower else -1
        self._upper, self._lower = upper, lower
        self.line = lower if self.direction == -1 else upper
        return self.direction


class DirectionalIndex:
    """Wilder 正负 DI；真波幅无效时沿用最近有效分量。"""

    def __init__(self, length: int) -> None:
        self.length=length
        self.value: tuple[float,float] | None=None
        self._previous: tuple[float,float,float] | None=None
        self._seed: list[tuple[float,float,float]]=[]
        self._smooth: tuple[float,float,float] | None=None

    def update(self, close: float, high: float, low: float) -> tuple[float,float] | None:
        previous,self._previous=self._previous,(close,high,low)
        if previous is None:
            return None
        prior_close,prior_high,prior_low=previous
        up,down=high-prior_high,prior_low-low
        sample=(max(high-low,high-prior_close,prior_close-low),
                up if up>0 and up>down else 0.,down if down>0 and down>up else 0.)
        if self._smooth is None:
            self._seed.append(sample)
            if len(self._seed)<self.length:
                return None
            self._smooth=tuple(sum(values)/self.length for values in zip(*self._seed))
            self._seed.clear()
        else:
            self._smooth=tuple(old+(new-old)/self.length for old,new in zip(self._smooth,sample,strict=True))
        tr,plus,minus=self._smooth
        if tr>0:
            self.value=plus/tr,minus/tr
        return self.value


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None



class RegimeSupertrendSignal:
    """Supertrend 与波动／方向状态同向才发市价；保留源缺值时的空侧映射。"""

    def __init__(self, config: RegimeSupertrendConfig) -> None:
        self.cfg=config
        self._supertrend=SupertrendLine(config)
        self._atr=WilderAtr(config.range_atr_length)
        self._atr_window: deque[float]=deque(maxlen=config.range_average_length)
        self._atr_ema=Ema(config.range_average_length)
        self._di=DirectionalIndex(config.di_length)
        self._adx_seed: list[float]=[]
        self._adx: float | None=None
        self._types: deque[int]=deque(maxlen=config.regime_length)

    def update(self, price: float, high: float, low: float) -> tuple[int,bool,bool]:
        cfg=self.cfg
        direction=self._supertrend.update(price,high,low)
        self._atr.update(high,low,price)
        atr=self._atr.value
        average=None
        if atr is not None:
            self._atr_window.append(atr)
            if cfg.range_average_type=="EMA":
                average=self._atr_ema.update(atr)
            elif len(self._atr_window)==cfg.range_average_length:
                average=sum(self._atr_window)/cfg.range_average_length
        di=self._di.update(price,high,low)
        if di is not None:
            plus,minus=di
            dx=100*abs(plus-minus)/(plus+minus if plus+minus else 1)
            if self._adx is None:
                self._adx_seed.append(dx)
                if len(self._adx_seed)==cfg.adx_length:
                    self._adx=sum(self._adx_seed)/cfg.adx_length
                    self._adx_seed.clear()
            else:
                self._adx+=(dx-self._adx)/cfg.adx_length
        regime=-1
        if di is not None and atr is not None and self._adx is not None:
            sideways=(cfg.use_atr_filter and average is not None and atr<=average) or (
                cfg.use_adx_filter and self._adx<=cfg.adx_limit
            )
            self._types.append(0 if sideways else 1 if di[0]>di[1] else -1)
            if len(self._types)==cfg.regime_length:
                # 半整数向上取整，包含负数的零侧边界。
                regime=floor(sum(self._types)/cfg.regime_length+.5)
        if direction==-1 and regime>0:
            return 1,False,False
        if direction!=-1 and regime<0:
            return -1,False,False
        return 0,False,False


class RegimeSupertrend(Strategy):
    def __init__(self, config: RegimeSupertrendConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.range_average_type not in ("SMA","EMA"):
            raise ValueError("Invalid ATR average type")
        if not 1 <= config.regime_length <= 5:
            raise ValueError("Invalid regime length")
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
        direction, close_long, close_short = self._signal.update(price,float(bar.high),float(bar.low))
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
            decision = capital_fraction_decision(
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
        self._signal = RegimeSupertrendSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
