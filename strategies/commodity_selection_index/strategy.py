from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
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


class _WilderRma:
    """Pine-compatible Wilder moving average with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._seed: list[float] = []
        self.initialized = False

    def update(self, value: float) -> float | None:
        if not self.initialized:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            self.initialized = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value


class _WilderAdx:
    """Reproduce the FMZ Pine v3 directional movement and ADX calculation."""

    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus_dm = _WilderRma(length)
        self._minus_dm = _WilderRma(length)
        self._dx = _WilderRma(length)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_high is None:
            self._previous_high = high
            self._previous_low = low
            self._previous_close = close
            return

        assert self._previous_low is not None
        assert self._previous_close is not None
        up = high - self._previous_high
        down = self._previous_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        smoothed_tr = self._tr.update(true_range)
        smoothed_plus = self._plus_dm.update(plus_dm)
        smoothed_minus = self._minus_dm.update(minus_dm)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        if smoothed_tr is None or smoothed_plus is None or smoothed_minus is None:
            return

        plus = 0.0 if smoothed_tr == 0.0 else 100.0 * smoothed_plus / smoothed_tr
        minus = 0.0 if smoothed_tr == 0.0 else 100.0 * smoothed_minus / smoothed_tr
        total = plus + minus
        dx = abs(plus - minus) / (1.0 if total == 0.0 else total)
        smoothed_dx = self._dx.update(dx)
        if smoothed_dx is not None:
            self.value = 100.0 * smoothed_dx
            self.initialized = True


def _position_signal(csi: float, csi_average: float, previous: int, reverse: bool) -> int:
    """Return 1 for long, -1 for short, or the previous side on equality."""
    if csi < csi_average:
        signal = 1
    elif csi > csi_average:
        signal = -1
    else:
        signal = previous
    return -signal if reverse else signal


class CommoditySelectionIndexConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    point_value: PositiveFloat = 50.0
    margin: PositiveFloat = 3000.0
    commission: PositiveFloat = 10.0
    length: PositiveInt = 14
    trade_reverse: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    warmup_days: PositiveInt = 7


class CommoditySelectionIndex(Strategy):
    """Trade the FMZ Commodity Selection Index signal on hourly bars.

    The source enters long when CSI is below its moving average and short when
    CSI is above it. Equal values retain the prior signal. The source defines no
    stop-loss or take-profit, so positions change only when the signal reverses.
    """

    def __init__(self, config: CommoditySelectionIndexConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        self._atr = AverageTrueRange(length, ma_type=MovingAverageType.WILDER)
        self._adx = _WilderAdx(length)
        self._adx_history: deque[float] = deque(maxlen=length + 1)
        self._csi_history: deque[float] = deque(maxlen=length)
        self._raw_signal = 0
        self._last_close = 0.0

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
        desired_side = self._advance(bar)
        if desired_side is not None:
            self._rebalance(desired_side, self._last_close)

    def _rebalance(self, desired: int, close: float) -> None:
        """CSI 目标持续按真实净仓收敛，反向时先撤单再平仓。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        target_side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            stale = target_side is None or order.side != target_side or (desired == 1 and is_short) or (desired == -1 and is_long)
            if stale and (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_long or is_short:
            if (desired == 1 and is_short) or (desired == -1 and is_long):
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(desired, close)

    def _pending_orders(self) -> list:
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _advance(self, bar: Bar) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._last_close = close
        self._atr.update_raw(high, low, close)
        self._adx.update(high, low, close)
        if not (self._atr.initialized and self._adx.initialized):
            return None

        self._adx_history.append(self._adx.value)
        length = int(self.config.length)
        if len(self._adx_history) < length + 1:
            return None
        adxr = (self._adx_history[-1] + self._adx_history[0]) * 0.5
        scale = 100.0 * (
            float(self.config.point_value)
            / float(self.config.margin) ** 0.5
            / (150.0 + float(self.config.commission))
        )
        csi = scale * float(self._atr.value) * adxr
        self._csi_history.append(csi)
        if len(self._csi_history) < length:
            return None
        csi_average = sum(self._csi_history) / length
        raw_signal = _position_signal(csi, csi_average, self._raw_signal, False)
        self._raw_signal = raw_signal
        return -raw_signal if self.config.trade_reverse else raw_signal

    def _enter(self, side: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order_side = OrderSide.BUY if side == 1 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        """按当前权益、持仓和未完成开仓单预留计算受管开仓量。"""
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
            # 快照不可用时禁止增仓；reduce-only 平仓仍独立执行。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="commodity-selection-index", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="commodity-selection-index", instrument_id=str(self.config.instrument_id),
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
        length = int(self.config.length)
        self._atr = AverageTrueRange(length, ma_type=MovingAverageType.WILDER)
        self._adx = _WilderAdx(length)
        self._adx_history.clear()
        self._csi_history.clear()
        self._raw_signal = 0
        self._last_close = 0.0
