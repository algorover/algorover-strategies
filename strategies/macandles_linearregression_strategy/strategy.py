# 原始逻辑作者：HeWhoMustNotBeNamed。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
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

STRATEGY_SLUG = "macandles-linearregression-strategy"


class StockSmoothedRegressionConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_length: PositiveInt
    momentum_length: PositiveInt
    percentile_window: PositiveInt
    upper_scale: float
    lower_scale: float
    band_multiple: float
    aggressive_entry: bool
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

def _weighted(values: deque[float]) -> float:
    return 2 * sum(weight * value for weight, value in enumerate(values, 1)) / (len(values) * (len(values) + 1))


class Hull:
    """用两条输入 WMA 的差值和根号周期 WMA 递推 Hull。"""

    def __init__(self, length: int) -> None:
        self._full: deque[float] = deque(maxlen=length)
        self._half: deque[float] = deque(maxlen=length // 2)
        self._raw: deque[float] = deque(maxlen=max(1, int(length ** 0.5 + 0.5)))

    def update(self, close: float) -> float | None:
        self._full.append(close)
        self._half.append(close)
        if len(self._full) < self._full.maxlen:
            return None
        self._raw.append(2 * _weighted(self._half) - _weighted(self._full))
        return _weighted(self._raw) if len(self._raw) == self._raw.maxlen else None


class SmoothedTrend:
    """趋势分支先平滑三条价格，再以其真波幅的均线跟踪上下界。"""

    def __init__(self) -> None:
        self._prices = tuple(deque(maxlen=200) for _ in range(3))
        self._ranges: deque[float] = deque(maxlen=200)
        self._previous_close: float | None = None
        self._lower: float | None = None
        self._upper: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> int:
        for window, value in zip(self._prices, (high, low, close)):
            window.append(value)
        if len(self._prices[0]) < 200:
            return self.direction
        mean_high, mean_low, mean_close = (sum(window) / 200 for window in self._prices)
        previous, self._previous_close = self._previous_close, mean_close
        if previous is None:
            return self.direction
        self._ranges.append(max(mean_high, previous) - min(mean_low, previous))
        if len(self._ranges) < 200:
            return self.direction
        atr = sum(self._ranges) / 200
        lower, upper = mean_close - atr, mean_close + atr
        prior_lower = lower if self._lower is None else self._lower
        prior_upper = upper if self._upper is None else self._upper
        self._lower = max(lower, prior_lower) if previous > prior_lower else lower
        self._upper = min(upper, prior_upper) if previous < prior_upper else upper
        if self.direction < 0 and mean_close > prior_upper:
            self.direction = 1
        elif self.direction > 0 and mean_close < prior_lower:
            self.direction = -1
        return self.direction


class StockSmoothedRegressionSignal:
    """离线实现默认 Hull 收盘、EMA 动量和回归状态，颜色只用作内部枚举。"""

    def __init__(self, cfg: StockSmoothedRegressionConfig) -> None:
        self.cfg = cfg
        self._hull = Hull(cfg.hull_length)
        self._ema = Ema(cfg.momentum_length)
        self._trend = SmoothedTrend()
        self._momentum: deque[float] = deque(maxlen=cfg.momentum_length)
        self._extremes: deque[float] = deque(maxlen=cfg.percentile_window)
        self._bands: deque[str] = deque(maxlen=3)
        self._regression: float | None = None
        self._color = "orange"

    def update(self, price: float, high: float, low: float) -> tuple[bool, bool]:
        direction = self._trend.update(high, low, price)
        close = self._hull.update(price)
        if close is None:
            return False, False
        momentum = close - self._ema.update(close)
        self._momentum.append(momentum)
        self._extremes.append(momentum)
        mean = sum(self._momentum) / len(self._momentum)
        full = len(self._momentum) == self._momentum.maxlen
        dev = (sum((value - mean) ** 2 for value in self._momentum) / len(self._momentum)) ** 0.5
        deviation = self.cfg.band_multiple * dev
        upper = (full and momentum >= mean + deviation) or momentum >= max(self._extremes) * self.cfg.upper_scale
        lower = (full and momentum <= mean - deviation) or momentum <= min(self._extremes) * self.cfg.lower_scale
        self._bands.append("lime" if upper else "orange" if lower else "silver")

        old_color = self._color
        if full:
            n = len(self._momentum)
            center = (n - 1) / 2
            covariance = sum((index - center) * value for index, value in enumerate(self._momentum))
            reg = mean + 6 * covariance / (n * (n + 1))
            prior, self._regression = self._regression, reg
            previous = 0 if prior is None else prior
            if reg > 0:
                self._color = "green" if reg > previous else "lime"
            else:
                self._color = "orange" if reg < previous else "orange"
        recover = self._color == "orange" and old_color == "red"
        aggressive = self.cfg.aggressive_entry and self._color == "green" and old_color != "green"
        exit_pattern = tuple(self._bands) == ("silver", "orange", "orange")
        return (
            full and direction > 0 and (recover or aggressive),
            exit_pattern and (self._color != "green" or not self.cfg.aggressive_entry),
        )


class StockSmoothedRegression(Strategy):
    def __init__(self, config: StockSmoothedRegressionConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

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
        enter, exit_signal = self._signal.update(price, float(bar.high), float(bar.low))
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if positions and (
            exit_signal or any(
                price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100)
                for position in positions
            )
        ):
            self._exit_latched = True
            self._entry_blocked = enter

        if self._exit_latched:
            if working or inflight:
                # 先撤仍在工作的开仓单。撤单与成交竞态结束后再读取实际仓位。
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
            self._exit_latched = False
            self._close_requested = False
            self._cancel_requested.clear()
            return
        if positions or working or inflight:
            return
        if enter and not self._entry_blocked:
            # 每个连续信号只提交一次。定量拒绝、订单拒绝或安全退出后需等待信号复位。
            self._entry_blocked = True
            self._submit_entry(price)

    def _submit_entry(self, price: float) -> None:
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
                rounder=lambda raw: instrument.make_qty(
                    int(raw) if self.config.instrument_id.venue.value == "ALPACA" else raw,
                    round_down=True,
                ),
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
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = StockSmoothedRegressionSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False
