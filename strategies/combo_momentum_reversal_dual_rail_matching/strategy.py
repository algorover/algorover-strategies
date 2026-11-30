from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class _WilderAverage:
    """Pine-compatible RMA with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class ComboSignalEngine:
    """Incremental implementation of the two persistent Pine signal legs."""

    def __init__(
        self,
        *,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        r: int,
        ecsi_length: int,
        big_point_value: float,
        smooth_length: int,
        sell_zone: float,
        buy_zone: float,
        reverse: bool,
    ) -> None:
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.r = r
        self.ecsi_length = ecsi_length
        self.big_point_value = big_point_value
        self.smooth_length = smooth_length
        self.sell_zone = sell_zone
        self.buy_zone = buy_zone
        self.reverse = reverse
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=3)
        self._raw_stoch: deque[float] = deque(maxlen=k_smoothing)
        self._fast_stoch: deque[float] = deque(maxlen=d_length)
        self._tr_rma = _WilderAverage(ecsi_length)
        self._plus_rma = _WilderAverage(ecsi_length)
        self._minus_rma = _WilderAverage(ecsi_length)
        self._dx_rma = _WilderAverage(ecsi_length)
        self._csi: deque[float] = deque(maxlen=smooth_length)
        self._previous_adx: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.reversal_position = 0
        self.ecsi_position = 0

    def update(self, high: float, low: float, close: float) -> int | None:
        previous_close = self._previous_close
        previous_high = self._previous_high
        previous_low = self._previous_low
        self._previous_close = close
        self._previous_high = high
        self._previous_low = low
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        fast: float | None = None
        slow: float | None = None
        if len(self._highs) == self.length:
            lowest = min(self._lows)
            highest = max(self._highs)
            raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._raw_stoch.append(raw)
            if len(self._raw_stoch) == self.k_smoothing:
                fast = sum(self._raw_stoch) / self.k_smoothing
                self._fast_stoch.append(fast)
                if len(self._fast_stoch) == self.d_length:
                    slow = sum(self._fast_stoch) / self.d_length

        if fast is not None and slow is not None and len(self._closes) == 3:
            close_two_bars_ago, prior_close, _ = self._closes
            if close_two_bars_ago < prior_close and close > prior_close and fast < slow and fast > self.level:
                self.reversal_position = 1
            elif close_two_bars_ago > prior_close and close < prior_close and fast > slow and fast < self.level:
                self.reversal_position = -1

        adx: float | None = None
        true_range: float | None = None
        if previous_close is not None and previous_high is not None and previous_low is not None:
            up = high - previous_high
            down = previous_low - low
            true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
            trur = self._tr_rma.update(true_range)
            plus_avg = self._plus_rma.update(up if up > down and up > 0.0 else 0.0)
            minus_avg = self._minus_rma.update(down if down > up and down > 0.0 else 0.0)
            if trur is not None and plus_avg is not None and minus_avg is not None:
                plus = 0.0 if trur == 0.0 else 100.0 * plus_avg / trur
                minus = 0.0 if trur == 0.0 else 100.0 * minus_avg / trur
                total = plus + minus
                dx = 100.0 * abs(plus - minus) / (1.0 if total == 0.0 else total)
                adx = self._dx_rma.update(dx)

        if adx is not None and self._previous_adx is not None and true_range is not None:
            adxr = (adx + self._previous_adx) * 0.5
            scale = 100.0 * (self.big_point_value / math.sqrt(self.r) / 155.0)
            result = scale * adxr * true_range / self.ecsi_length
            csi = result / close if close > 0.0 else 0.0
            self._csi.append(csi)
            if len(self._csi) == self.smooth_length:
                smoothed_csi = sum(self._csi) / self.smooth_length
                if smoothed_csi > self.buy_zone:
                    self.ecsi_position = 1
                elif smoothed_csi <= self.sell_zone:
                    self.ecsi_position = -1
        if adx is not None:
            self._previous_adx = adx

        if fast is None or slow is None or len(self._csi) < self.smooth_length:
            return None
        signal = 0
        if self.reversal_position == 1 and self.ecsi_position == 1:
            signal = 1
        elif self.reversal_position == -1 and self.ecsi_position == -1:
            signal = -1
        return -signal if self.reverse else signal

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._tr_rma.reset()
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._dx_rma.reset()
        self._csi.clear()
        self._previous_adx = None
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.reversal_position = 0
        self.ecsi_position = 0


class ComboMomentumReversalDualRailMatchingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    r: PositiveInt = 32
    ecsi_length: PositiveInt = 1
    big_point_value: PositiveFloat = 1.0
    smooth_length: PositiveInt = 5
    sell_zone: PositiveFloat = 0.06
    buy_zone: PositiveFloat = 0.02
    reverse: bool = False
    warmup_days: PositiveInt = 2


class ComboMomentumReversalDualRailMatching(Strategy):
    """FMZ 433069 hourly 123 reversal and Ergodic CSI combination."""

    def __init__(self, config: ComboMomentumReversalDualRailMatchingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = ComboSignalEngine(
            length=int(config.length),
            k_smoothing=int(config.k_smoothing),
            d_length=int(config.d_length),
            level=float(config.level),
            r=int(config.r),
            ecsi_length=int(config.ecsi_length),
            big_point_value=float(config.big_point_value),
            smooth_length=int(config.smooth_length),
            sell_zone=float(config.sell_zone),
            buy_zone=float(config.buy_zone),
            reverse=config.reverse,
        )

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        signal = self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if trade and signal is not None:
            self._rebalance(signal, bar.close.as_double())
        return signal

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

    def _pending_orders(self) -> list:
        """合并开放与在途委托；原始订单对象只处理一次。"""
        trade_id = self.config.instrument_id
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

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
                strategy_slug="combo-momentum-reversal-dual-rail-matching", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-momentum-reversal-dual-rail-matching", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
