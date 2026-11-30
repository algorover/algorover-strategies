from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class Combo123RviStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric inputs in the FMZ Pine source."""

    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    reversal_level: PositiveFloat = 50.0
    rvi_period: PositiveInt = 10
    rvi_buy_zone: PositiveFloat = 30.0
    rvi_sell_zone: PositiveFloat = 70.0
    reverse: bool = False
    warmup_days: PositiveInt = 14


class Combo123RviStrategy(Strategy):
    """Combine the persistent 123 reversal and relative-volatility signals."""

    def __init__(self, config: Combo123RviStrategyConfig) -> None:
        super().__init__(config)
        if config.rvi_buy_zone >= config.rvi_sell_zone:
            raise ValueError("rvi_buy_zone must be below rvi_sell_zone")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=config.stochastic_length)
        self._lows: deque[float] = deque(maxlen=config.stochastic_length)
        self._closes: deque[float] = deque(maxlen=max(config.stochastic_length, config.rvi_period) + 2)
        self._raw_k: deque[float] = deque(maxlen=config.k_smoothing)
        self._fast_k: deque[float] = deque(maxlen=config.d_length)
        self._rvi_prices: deque[float] = deque(maxlen=config.rvi_period)
        self._reversal_position = 0
        self._rvi_position = 0
        self._smoothed_up = 0.0
        self._smoothed_down = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data.high.as_double(), data.low.as_double(), data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._rebalance(signal, bar.close.as_double())

    def _update_signal(self, high: float, low: float, close: float) -> int:
        """Update both Pine state machines and return -1, 0, or 1."""
        previous_close = self._closes[-1] if self._closes else None
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._rvi_prices.append(close)
        fast = self._update_stochastic(close)
        self._update_reversal(fast)
        self._update_rvi(previous_close, close)
        signal = self._reversal_position if self._reversal_position == self._rvi_position else 0
        return -signal if self.config.reverse else signal

    def _update_stochastic(self, close: float) -> float | None:
        if len(self._highs) < self.config.stochastic_length:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_k.append(raw)
        if len(self._raw_k) < self.config.k_smoothing:
            return None
        fast = sum(self._raw_k) / len(self._raw_k)
        self._fast_k.append(fast)
        return fast

    def _update_reversal(self, fast: float | None) -> None:
        if fast is None or len(self._fast_k) < self.config.d_length or len(self._closes) < 3:
            return
        slow = sum(self._fast_k) / len(self._fast_k)
        older, prior, current = self._closes[-3], self._closes[-2], self._closes[-1]
        if older < prior and current > prior and fast < slow and fast > self.config.reversal_level:
            self._reversal_position = 1
        elif older > prior and current < prior and fast > slow and fast < self.config.reversal_level:
            self._reversal_position = -1

    def _update_rvi(self, previous_close: float | None, close: float) -> None:
        if previous_close is None or len(self._rvi_prices) < self.config.rvi_period:
            return
        mean = sum(self._rvi_prices) / len(self._rvi_prices)
        deviation = sqrt(sum((price - mean) ** 2 for price in self._rvi_prices) / len(self._rvi_prices))
        up = deviation if close > previous_close else 0.0
        down = 0.0 if close > previous_close else deviation
        self._smoothed_up = (13.0 * self._smoothed_up + up) / 14.0
        self._smoothed_down = (13.0 * self._smoothed_down + down) / 14.0
        denominator = self._smoothed_up + self._smoothed_down
        if denominator == 0.0:
            return
        value = 100.0 * self._smoothed_up / denominator
        if value < self.config.rvi_buy_zone:
            self._rvi_position = -1
        elif value > self.config.rvi_sell_zone:
            self._rvi_position = 1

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
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float):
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
                strategy_slug="combo-123-reversal-relative-volatility-index", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-relative-volatility-index", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_k.clear()
        self._fast_k.clear()
        self._rvi_prices.clear()
        self._reversal_position = 0
        self._rvi_position = 0
        self._smoothed_up = 0.0
        self._smoothed_down = 0.0
