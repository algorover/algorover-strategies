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

STRATEGY_SLUG = "momentumsync-psar-rsiadx-filtered-3-tier-exit"


class PsarDelayedExitLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: float
    sar_increment: float
    sar_maximum: float
    rsi_length: PositiveInt
    adx_length: PositiveInt
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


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


class _ParabolicSarState:
    """按已收盘 K 线推进抛物线 SAR。"""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.uptrend = True
        self.ep: float | None = None
        self.sar: float | None = None
        self.af = start
        self.next_bar_sar: float | None = None
        self._bar_index = -1
        self._previous_low = 0.0
        self._previous_high = 0.0
        self._previous_close = 0.0
        self._second_previous_low = 0.0
        self._second_previous_high = 0.0

    def update(self, high: float, low: float, close: float) -> float | None:
        """累计已收盘 K 线，预热后返回 SAR 数值。"""
        self._bar_index += 1
        if self._bar_index == 0:
            self._previous_low = low
            self._previous_high = high
            self._previous_close = close
            return None

        first_trend_bar = False
        sar = self.next_bar_sar
        if self._bar_index == 1:
            if close > self._previous_close:
                self.uptrend = True
                self.ep = high
                previous_sar = self._previous_low
                previous_ep = high
            else:
                self.uptrend = False
                self.ep = low
                previous_sar = self._previous_high
                previous_ep = low
            first_trend_bar = True
            sar = previous_sar + self._start * (previous_ep - previous_sar)
        if sar is not None:
            if self.uptrend and sar > low:
                first_trend_bar = True
                self.uptrend = False
                sar = max(self.ep if self.ep is not None else high, high)
                self.ep = low
                self.af = self._start
            elif not self.uptrend and sar < high:
                first_trend_bar = True
                self.uptrend = True
                sar = min(self.ep if self.ep is not None else low, low)
                self.ep = high
                self.af = self._start

        if not first_trend_bar and sar is not None and self.ep is not None:
            if self.uptrend and high > self.ep:
                self.ep = high
                self.af = min(self.af + self._increment, self._maximum)
            elif not self.uptrend and low < self.ep:
                self.ep = low
                self.af = min(self.af + self._increment, self._maximum)

        if sar is not None:
            if self.uptrend:
                sar = min(sar, self._previous_low)
                if self._bar_index > 1:
                    sar = min(sar, self._second_previous_low)
            else:
                sar = max(sar, self._previous_high)
                if self._bar_index > 1:
                    sar = max(sar, self._second_previous_high)

        self.sar = sar
        self.next_bar_sar = (
            sar + self.af * (self.ep - sar)
            if sar is not None and self.ep is not None
            else None
        )
        self._second_previous_low = self._previous_low
        self._second_previous_high = self._previous_high
        self._previous_low = low
        self._previous_high = high
        self._previous_close = close
        return sar


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _Dmi:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        self.plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        self.minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = self.plus_di + self.minus_di
        dx = abs(self.plus_di - self.minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = adx_r * 100


class PsarTimingSignal:
    """首两级退出仅供图形显示；看跌翻转后三根才真正退出。"""

    def __init__(self, config: PsarDelayedExitLongConfig) -> None:
        self._sar = _ParabolicSarState(config.sar_start, config.sar_increment, config.sar_maximum)
        self._rsi = WilderRsi(config.rsi_length)
        self._dmi = _Dmi(config.adx_length, config.adx_length)
        self._prior_sides: deque[int] = deque(maxlen=2)
        self._index = -1
        self._bearish_index: int | None = None

    def update(self, high: float, low: float, close: float, in_long: bool) -> tuple[bool,bool]:
        self._index += 1
        sar = self._sar.update(high, low, close)
        rsi = self._rsi.update(close)
        self._dmi.update(high, low, close)
        side = int(sar < close) - int(sar > close) if sar is not None else 0
        bullish = side == 1 and list(self._prior_sides) == [-1, -1]
        bearish = side == -1 and list(self._prior_sides) == [1, 1]
        self._prior_sides.append(side)
        if not in_long:
            # 外部保护平仓后清理本次交易的延迟计数。
            self._bearish_index = None
        elif bearish and self._bearish_index is None:
            self._bearish_index = self._index
        exit_signal = self._bearish_index is not None and self._index - self._bearish_index == 3
        if exit_signal:
            self._bearish_index = None
        adx = self._dmi.adx
        return bullish and rsi is not None and rsi > 40 and adx is not None and adx > 18, exit_signal


class PsarDelayedExitLong(Strategy):
    def __init__(self, config: PsarDelayedExitLongConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not 0 < config.sar_start <= config.sar_maximum or not 0 < config.sar_increment <= config.sar_maximum:
            raise ValueError("SAR acceleration settings are inconsistent")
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
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id) if allow_orders else []
        in_long = any(position.side == PositionSide.LONG for position in positions)
        enter, exit_signal = self._signal.update(float(bar.high), float(bar.low), price, in_long)
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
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

    def _submit_entry(self, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            budget = snapshot.current_equity * float(self.config.leverage)
            nominal = float(self.config.entry_base_quantity) * price
            size_multiplier = nominal / budget if budget > 0 else 1.0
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
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = PsarTimingSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False
