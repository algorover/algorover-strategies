from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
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


def stochastic_value(close: float, highs: list[float], lows: list[float]) -> float:
    """Return the Pine-compatible stochastic value for one completed bar."""
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return 0.0
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal_position(
    *,
    closes: list[float],
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    """Update the persistent 123 reversal direction from the current bar."""
    if len(closes) < 3:
        return previous
    if closes[-3] < closes[-2] and closes[-1] > closes[-2] and fast < slow and fast > level:
        return 1
    if closes[-3] > closes[-2] and closes[-1] < closes[-2] and fast > slow and fast < level:
        return -1
    return previous


def combined_position(reversal: int, t3: int, reverse: bool) -> int:
    """Return the aligned component direction, optionally reversed."""
    position = reversal if reversal == t3 else 0
    return -position if reverse else position


class _Ema:
    """Minimal Pine-style EMA state used by the six-stage T3 calculation."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class ComboSignalState:
    """Maintain the exact bar-close state of the two FMZ signal components."""

    def __init__(
        self,
        *,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        t3_length: int,
        t3_volume_factor: float,
        reverse: bool,
    ) -> None:
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.t3_volume_factor = t3_volume_factor
        self.reverse = reverse
        self.closes: deque[float] = deque(maxlen=3)
        self.highs: deque[float] = deque(maxlen=length)
        self.lows: deque[float] = deque(maxlen=length)
        self.raw_stochastic: deque[float] = deque(maxlen=k_smoothing)
        self.fast_history: deque[float] = deque(maxlen=d_length)
        self.emas = [_Ema(t3_length) for _ in range(6)]
        self.reversal = 0
        self.t3 = 0

    @property
    def initialized(self) -> bool:
        return len(self.fast_history) == self.d_length

    def update(self, *, high: float, low: float, close: float) -> int | None:
        """Consume a completed bar and return its combined position when ready."""
        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)

        stage = close
        ema_values: list[float] = []
        for ema in self.emas:
            stage = ema.update(stage)
            ema_values.append(stage)
        factor = self.t3_volume_factor
        c1 = -(factor**3)
        c2 = 3.0 * factor**2 + 3.0 * factor**3
        c3 = -6.0 * factor**2 - 3.0 * factor - 3.0 * factor**3
        c4 = 1.0 + 3.0 * factor + factor**3 + 3.0 * factor**2
        t3_average = c1 * ema_values[5] + c2 * ema_values[4] + c3 * ema_values[3] + c4 * ema_values[2]
        if t3_average > close:
            self.t3 = -1
        elif t3_average < close:
            self.t3 = 1

        if len(self.highs) < self.length:
            return None
        raw = stochastic_value(close, list(self.highs), list(self.lows))
        self.raw_stochastic.append(raw)
        if len(self.raw_stochastic) < self.k_smoothing:
            return None
        fast = sum(self.raw_stochastic) / len(self.raw_stochastic)
        self.fast_history.append(fast)
        if len(self.fast_history) < self.d_length:
            return None
        slow = sum(self.fast_history) / len(self.fast_history)
        self.reversal = reversal_position(
            closes=list(self.closes),
            fast=fast,
            slow=slow,
            level=self.level,
            previous=self.reversal,
        )
        return combined_position(self.reversal, self.t3, self.reverse)

    def reset(self) -> None:
        self.closes.clear()
        self.highs.clear()
        self.lows.clear()
        self.raw_stochastic.clear()
        self.fast_history.clear()
        for ema in self.emas:
            ema.reset()
        self.reversal = 0
        self.t3 = 0


class Combo123ReversalT3Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the combined 123 reversal and T3 strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    t3_length: PositiveInt = 5
    t3_volume_factor: PositiveFloat = 0.7
    reverse: bool = False
    warmup_days: PositiveInt = 2


class Combo123ReversalT3(Strategy):
    """Trade only when the persistent 123 reversal and T3 directions agree."""

    def __init__(self, config: Combo123ReversalT3Config) -> None:
        super().__init__(config)
        if config.level > 100.0:
            raise ValueError("level must be less than or equal to 100")
        required_bars = config.length + config.k_smoothing + config.d_length - 2
        required = config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.signal = ComboSignalState(
            length=config.length,
            k_smoothing=config.k_smoothing,
            d_length=config.d_length,
            level=float(config.level),
            t3_length=config.t3_length,
            t3_volume_factor=float(config.t3_volume_factor),
            reverse=config.reverse,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        position = self._update_signal(bar)
        if position is not None:
            self._rebalance(position, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> int | None:
        return self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _rebalance(self, desired: int, close: float) -> None:
        """按每根实时 K 线的目标与真实持仓收敛，并撤销过期增仓单。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        target_side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            stale = (target_side is None or order.side != target_side
                     or (desired == 1 and is_short) or (desired == -1 and is_long))
            # SUBMITTED/PENDING_UPDATE 也可能在途；只排除已经请求撤销的委托。
            cancellable = order.is_open or order.is_inflight or order.is_active_local
            if stale and cancellable and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_short) or (desired == -1 and is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if desired == 1 and not is_long:
            self._enter(OrderSide.BUY, close)
        elif desired == -1 and not is_short:
            self._enter(OrderSide.SELL, close)

    def _pending_orders(self) -> list:
        """合并开放和在途委托，同一对象只处理一次。"""
        trade_id = self.config.instrument_id
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def _qty(self, price: float):
        """从当前权益、持仓和预留开仓单取得 V3 受管开仓量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except RuntimeError:
            # 快照不可用时禁止增仓；平仓仍走独立 reduce-only 路径。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="combo-123-reversal-t3", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-t3", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.signal.reset()

    def on_reset(self) -> None:
        self.signal.reset()
