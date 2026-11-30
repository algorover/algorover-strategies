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

STRATEGY_SLUG = "ichimoku-ema-rsi-crypto-only-long-strategy"


class CloudFilterStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enable_ema: bool
    enable_stoch: bool
    ema_fast: PositiveInt
    ema_slow: PositiveInt
    conversion_length: PositiveInt
    base_length: PositiveInt
    span_length: PositiveInt
    rsi_length: PositiveInt
    stoch_length: PositiveInt
    smooth_k: PositiveInt
    smooth_d: PositiveInt
    rsi_source: str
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
class WilderRsi:
    def __init__(self, rsi_length: int) -> None:
        self.rsi_length = rsi_length
        self._previous_close = None
        self._seed_count = 0
        self._gain = 0.0
        self._loss = 0.0
        self.rsi: float | None = None

    def update(self, close: float) -> float | None:
        """返回 Wilder RSI，首批涨跌平均尚未齐备时返回 None。"""
        previous = self._previous_close
        self._previous_close = close
        if previous is None:
            return None

        gain, loss = max(close - previous, 0.0), max(previous - close, 0.0)
        length = self.rsi_length
        if self._seed_count < length:
            self._seed_count += 1
            self._gain += gain
            self._loss += loss
            if self._seed_count < length:
                return None
            self._gain /= length
            self._loss /= length
        else:
            self._gain = (self._gain * (length - 1) + gain) / length
            self._loss = (self._loss * (length - 1) + loss) / length
        if self._loss == 0:
            self.rsi = 100.0
        else:
            self.rsi = 100.0 - 100.0 / (1.0 + self._gain / self._loss)
        return self.rsi


def bar_price(source: str, opening: float, high: float, low: float, close: float) -> float:
    return {
        "open": opening, "high": high, "low": low, "close": close,
        "hl2": (high + low) / 2, "hlc3": (high + low + close) / 3,
        "ohlc4": (opening + high + low + close) / 4,
    }[source]


class CloudFilterSignal:
    def __init__(self, settings: CloudFilterStrategyConfig) -> None:
        self.settings = settings
        self.fast = Ema(settings.ema_fast)
        self.slow = Ema(settings.ema_slow)
        self.rsi = WilderRsi(settings.rsi_length)
        self.rsi_window: deque[float] = deque(maxlen=settings.stoch_length)
        self.k_raw: deque[float] = deque(maxlen=settings.smooth_k)
        self.d_raw: deque[float] = deque(maxlen=settings.smooth_d)
        self.stoch_spread: float | None = None
        self.clouds = tuple(deque(maxlen=length) for length in (
            settings.conversion_length,settings.base_length,settings.span_length,
        ))
        self.cloud: tuple[float,float] | None = None

    def update(self, opening: float, high: float, low: float, close: float) -> tuple[int,bool,bool]:
        """返回（空仓时允许的方向，平多，平空）；已有交易的入场由策略门禁抑制。"""
        fast,slow = self.fast.update(close),self.slow.update(close)
        crossup,crossdown = self._stoch_cross(bar_price(self.settings.rsi_source,opening,high,low,close))
        for window in self.clouds:
            window.append((high,low))
        if any(len(window)<window.maxlen for window in self.clouds):
            return 0,False,False
        conversion,base,span_b = (
            (max(high for high,_ in window)+min(low for _,low in window))/2 for window in self.clouds
        )
        span_a = (conversion+base)/2
        self.cloud = (span_a,span_b)
        green,red = close>opening,close<opening
        long = span_a>span_b and close>span_a and green
        short = span_a<span_b and close<span_a and red
        if self.settings.enable_ema:
            long = long and fast>slow
            short = short and fast<slow
        if self.settings.enable_stoch:
            long = long and crossup
            short = short and crossdown
        return int(long)-int(short),close<span_a and red,close>span_b and green

    def _stoch_cross(self, price: float) -> tuple[bool,bool]:
        rsi = self.rsi.update(price)
        previous = self.stoch_spread
        self.stoch_spread = None
        if rsi is None:
            return False,False
        self.rsi_window.append(rsi)
        if len(self.rsi_window)<self.rsi_window.maxlen:
            return False,False
        floor,ceiling = min(self.rsi_window),max(self.rsi_window)
        if floor==ceiling:
            return False,False
        self.k_raw.append(100*(rsi-floor)/(ceiling-floor))
        if len(self.k_raw)<self.k_raw.maxlen:
            return False,False
        k = sum(self.k_raw)/len(self.k_raw)
        self.d_raw.append(k)
        if len(self.d_raw)<self.d_raw.maxlen:
            return False,False
        spread = k-sum(self.d_raw)/len(self.d_raw)
        self.stoch_spread = spread
        return previous is not None and previous<=0<spread,previous is not None and previous>=0>spread


class CloudFilterStrategy(Strategy):
    def __init__(self, config: CloudFilterStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.rsi_source not in {"open","high","low","close","hl2","hlc3","ohlc4"}:
            raise ValueError("Unknown RSI input source")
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
        direction, close_long, close_short = self._signal.update(float(bar.open), float(bar.high), float(bar.low), price)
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
        # 原开仓分支要求零笔已开交易，退出同根不能排队反向入场。
        if positions:
            direction = 0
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
        self._signal = CloudFilterSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
