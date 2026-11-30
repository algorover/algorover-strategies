from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


def reversal_signal(
    older_close: float,
    previous_close: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
    previous_signal: int,
) -> int:
    """Return the persistent 123-reversal stance from the FMZ rules."""
    if older_close < previous_close and close > previous_close and fast < slow and fast > level:
        return 1
    if older_close > previous_close and close < previous_close and fast > slow and fast < level:
        return -1
    return previous_signal


def combined_signal(reversal: int, weighted_ema: int, reverse: bool) -> int:
    """Combine agreeing component stances and optionally invert the result."""
    signal = reversal if reversal == weighted_ema else 0
    return -signal if reverse else signal


class ComboReverseEmaVolumeWeightingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    ema_length: PositiveInt = 22
    reverse: bool = False
    warmup_days: PositiveInt = 2


class ComboReverseEmaVolumeWeighting(Strategy):
    """Combine a persistent 123 reversal stance with a volume-weighted EMA stance.

    The implementation preserves FMZ strategy 434579 on one-hour bars. A position
    exists only while both components agree; disagreement closes any open position.
    """

    def __init__(self, config: ComboReverseEmaVolumeWeightingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=3)
        self._highs: deque[float] = deque(maxlen=int(config.length))
        self._lows: deque[float] = deque(maxlen=int(config.length))
        self._raw_k: deque[float] = deque(maxlen=int(config.k_smoothing))
        self._fast_k: deque[float] = deque(maxlen=int(config.d_length))
        self._volume_price_ema = ExponentialMovingAverage(int(config.ema_length))
        self._volume_ema = ExponentialMovingAverage(int(config.ema_length))
        self._reversal_stance = 0
        self._weighted_stance = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        if signal is not None:
            self._rebalance(signal, bar.close.as_double())

    def _rebalance(self, desired: int, close: float) -> None:
        """每根实时 K 线按目标与真实持仓收敛，先撤过期增仓，再平旧仓。"""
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
            # SUBMITTED/PENDING_UPDATE 可撤，PENDING_CANCEL 不重复发起撤单。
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

    def _advance(self, bar: Bar) -> int | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._volume_price_ema.update_raw(volume * close)
        self._volume_ema.update_raw(volume)

        if len(self._highs) == self._highs.maxlen:
            lowest = min(self._lows)
            highest = max(self._highs)
            raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._raw_k.append(raw)
        if len(self._raw_k) == self._raw_k.maxlen:
            self._fast_k.append(sum(self._raw_k) / len(self._raw_k))

        ready = (
            len(self._closes) == 3
            and len(self._fast_k) == self._fast_k.maxlen
            and self._volume_price_ema.initialized
            and self._volume_ema.initialized
        )
        if not ready:
            return None

        fast = self._fast_k[-1]
        slow = sum(self._fast_k) / len(self._fast_k)
        self._reversal_stance = reversal_signal(
            self._closes[0],
            self._closes[1],
            self._closes[2],
            fast,
            slow,
            float(self.config.level),
            self._reversal_stance,
        )
        volume_ema = float(self._volume_ema.value)
        if volume_ema == 0.0:
            return None
        weighted_price = float(self._volume_price_ema.value) / volume_ema
        if weighted_price < self._closes[1]:
            self._weighted_stance = 1
        elif weighted_price > self._closes[1]:
            self._weighted_stance = -1
        return combined_signal(self._reversal_stance, self._weighted_stance, self.config.reverse)

    def _pending_orders(self) -> list:
        """合并开放与在途委托；原始订单对象只处理一次。"""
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
            ),
        )

    def _quantity(self, price: float):
        """按当前权益与已占用/预留敞口计算受管开仓数量。"""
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
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except RuntimeError:
            # 快照不可用时禁止增仓；reduce-only 平仓独立执行。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="combo-reverse-ema-volume-weighting", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-reverse-ema-volume-weighting", instrument_id=str(self.config.instrument_id),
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
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_k.clear()
        self._fast_k.clear()
        self._volume_price_ema.reset()
        self._volume_ema.reset()
        self._reversal_stance = 0
        self._weighted_stance = 0
