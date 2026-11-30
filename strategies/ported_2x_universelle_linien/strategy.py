# 原逻辑作者 LionTrader_，MPL-2.0。
from __future__ import annotations

from collections import deque
from math import exp, isqrt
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


STRATEGY_SLUG = "ported-2x-universelle-linien"


class Ported2xUniverselleLinienConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_side: str = 'both'
    first_type: str = 'EMA'
    first_source: str = 'close'
    first_period: PositiveInt = 21
    first_alma_offset: PositiveFloat = 0.85
    first_alma_sigma: PositiveFloat = 6.0
    second_type: str = 'SMA'
    second_source: str = 'close'
    second_period: PositiveInt = 50
    second_alma_offset: PositiveFloat = 0.85
    second_alma_sigma: PositiveFloat = 6.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.06
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.1


class Average:
    """按用户选择计算一条线，各自拥有独立窗口和递推状态。"""

    TYPES = ("SMA", "EMA", "WMA", "RMA", "SMMA", "VWMA", "HMA", "ALMA", "LSMA",
             "DEMA", "TEMA", "KAMA", "ZLEMA", "TMA", "McGinley", "VWAP", "price")
    DAY_NS = 86_400_000_000_000

    def __init__(self, kind: str, period: int, offset: float, sigma: float) -> None:
        if kind not in self.TYPES or not 0 <= offset <= 1 or sigma <= 0:
            raise ValueError("Invalid average type or ALMA settings")
        self.kind, self.period = kind, period
        self.offset, self.sigma = offset, sigma
        self.values = deque(maxlen=period + 1)
        self.volumes = deque(maxlen=period)
        self.smoothing = deque(maxlen=max(1, isqrt(period), (period + 2) // 2))
        self.ema: float | None = None
        self.ema2: float | None = None
        self.ema3: float | None = None
        self.result: float | None = None
        self.day: int | None = None
        self.weighted_price = self.volume_sum = 0.0

    @staticmethod
    def _ema(previous: float | None, value: float, alpha: float) -> float:
        return value if previous is None else previous + alpha * (value - previous)

    @staticmethod
    def _wma(rows: list[float]) -> float:
        return sum(i * value for i, value in enumerate(rows, 1)) / (len(rows) * (len(rows) + 1) / 2)

    def _recursive(self, value: float) -> float | None:
        n = self.period
        alpha = 2.0 / (n + 1)
        kind = self.kind
        if kind == "KAMA":
            if self.result is None:
                return value
            rows = list(self.values)
            volatility = sum(abs(b - a) for a, b in zip(rows, rows[1:]))
            ratio = abs(rows[-1] - rows[0]) / volatility if len(rows) > n and volatility > 0 else 0.0
            smooth = (ratio * (2 / 3 - 2 / 31) + 2 / 31) ** 2
            return self.result + smooth * (value - self.result)
        if kind == "ZLEMA":
            lag = n // 2
            if len(self.values) <= lag:
                return None
            value = 2 * value - self.values[-1-lag]
        self.ema = self._ema(self.ema, value, alpha)
        if kind == "McGinley":
            if self.result is None:
                return self.ema
            return self.result + (value - self.result) / (n * (value / self.result) ** 4)
        if kind in ("EMA", "ZLEMA"):
            return self.ema
        self.ema2 = self._ema(self.ema2, self.ema, alpha)
        if kind == "DEMA":
            return 2 * self.ema - self.ema2
        self.ema3 = self._ema(self.ema3, self.ema2, alpha)
        return 3 * (self.ema - self.ema2) + self.ema3

    def update(self, value: float, volume: float, timestamp: int) -> float | None:
        self.values.append(value)
        self.volumes.append(volume)
        n, kind = self.period, self.kind
        rows = list(self.values)[-n:]
        if kind == "price":
            return value
        if kind in ("EMA", "DEMA", "TEMA", "KAMA", "ZLEMA", "McGinley"):
            self.result = self._recursive(value)
            return self.result
        if kind == "VWAP":
            day = (timestamp - 1) // self.DAY_NS
            if day != self.day:
                self.day, self.weighted_price, self.volume_sum = day, 0.0, 0.0
            self.weighted_price += volume * value
            self.volume_sum += volume
            return self.weighted_price / self.volume_sum if self.volume_sum > 0 else None
        if kind == "TMA":
            half = (n + 2) // 2
            if len(rows) < half:
                return None
            self.smoothing.append(sum(rows[-half:]) / half)
            return sum(list(self.smoothing)[-half:]) / half if len(self.smoothing) >= half else None
        if len(rows) < n:
            return None
        if kind == "SMA":
            return sum(rows) / n
        if kind == "WMA":
            return self._wma(rows)
        if kind in ("RMA", "SMMA"):
            self.result = sum(rows) / n if self.result is None else self.result + (value - self.result) / n
            return self.result
        if kind == "VWMA":
            volume_sum = sum(self.volumes)
            return sum(v * q for v, q in zip(rows, self.volumes, strict=True)) / volume_sum if volume_sum > 0 else None
        if kind == "HMA":
            half, root = max(1, n // 2), max(1, isqrt(n))
            self.smoothing.append(2 * self._wma(rows[-half:]) - self._wma(rows))
            return self._wma(list(self.smoothing)[-root:]) if len(self.smoothing) >= root else None
        if kind == "ALMA":
            center, scale = self.offset * (n - 1), n / self.sigma
            weights = [exp(-(i - center) ** 2 / (2 * scale**2)) for i in range(n)]
            return sum(w * v for w, v in zip(weights, rows, strict=True)) / sum(weights)
        center = (n - 1) / 2
        average = sum(rows) / n
        if n == 1:
            return average
        slope = sum((i - center) * v for i, v in enumerate(rows)) / (n * (n * n - 1) / 12)
        return average + slope * center


class Signal:
    """返回 1/−1 入场，单侧模式以反向交叉发出平仓指令。"""

    SOURCES = ("open", "high", "low", "close", "hl2", "hlc3", "ohlc4")

    def __init__(self, config: Ported2xUniverselleLinienConfig) -> None:
        if config.trade_side not in ("both", "long", "short"):
            raise ValueError("Invalid trade_side")
        if config.first_source not in self.SOURCES or config.second_source not in self.SOURCES:
            raise ValueError("Invalid price source")
        self.config = config
        self.first = Average(config.first_type, config.first_period, config.first_alma_offset, config.first_alma_sigma)
        self.second = Average(config.second_type, config.second_period, config.second_alma_offset, config.second_alma_sigma)
        self.values: tuple[float | None, float | None] = (None, None)

    def update(self, bar: Bar) -> int | None:
        op, hi, lo, cl, volume = (v.as_double() for v in (bar.open, bar.high, bar.low, bar.close, bar.volume))
        prices = dict(zip(self.SOURCES, (op, hi, lo, cl, (hi + lo)/2, (hi + lo + cl)/3, (op + hi + lo + cl)/4), strict=True))
        before_first, before_second = self.values
        first = self.first.update(prices[self.config.first_source], volume, bar.ts_event)
        second = self.second.update(prices[self.config.second_source], volume, bar.ts_event)
        self.values = (first, second)
        if first is None or second is None or before_first is None or before_second is None:
            return None
        if first > second and before_first <= before_second:
            return 0 if self.config.trade_side == "short" else 1
        if first < second and before_first >= before_second:
            return 0 if self.config.trade_side == "long" else -1
        return None


class Ported2xUniverselleLinien(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: Ported2xUniverselleLinienConfig) -> None:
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
