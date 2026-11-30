from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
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


def _rising(values: deque[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    seq = list(values)[-(length + 1):]
    return all(seq[i] > seq[i - 1] for i in range(1, len(seq)))


def _falling(values: deque[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    seq = list(values)[-(length + 1):]
    return all(seq[i] < seq[i - 1] for i in range(1, len(seq)))


class ConsecutiveBarChannelReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    no_of_rises: PositiveInt = 1
    no_of_falls: PositiveInt = 1
    volume_confirm: bool = False
    channel_confirm: bool = True
    channel_type: str = "KC"
    channel_length: PositiveInt = 3
    channel_mult: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class ConsecutiveBarChannelReversalFlip(Strategy):
    """Consecutive bar streak plus Keltner/Bollinger channel counter-trend entries.

    FMZ index 4184 (Multi-Factor-Counter-Trend-Trading-Strategy.md). After consecutive
    falling closes with price below the lower channel, enter long; after consecutive
    rising closes with price above the upper channel, enter short. Optional volume
    rising confirmation. Source ``period: 10m`` unsupported on Binance →
    ``1-HOUR-LAST-EXTERNAL``; streak/channel lengths rescaled 10m→1h.
    """

    def __init__(self, config: ConsecutiveBarChannelReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.channel_length)
        self._closes: deque[float] = deque(maxlen=max(length + 5, 30))
        self._volumes: deque[float] = deque(maxlen=max(int(config.no_of_rises), int(config.no_of_falls)) + 2)
        self._highs: deque[float] = deque(maxlen=length + 2)
        self._lows: deque[float] = deque(maxlen=length + 2)
        self._channel_source: deque[float] = deque(maxlen=length + 2)
        self._kc_ema = ExponentialMovingAverage(length)
        self._kc_atr = AverageTrueRange(length, ma_type=MovingAverageType.WILDER)
        self._bb_sma = SimpleMovingAverage(length)
        self._rise_triangle_ready = False
        self._fall_triangle_ready = False
        self._rise_triangle_plotted = False
        self._fall_triangle_plotted = False
        self._prev_close: float | None = None
        self._pending_target = 0
        self._sizing_blocked_target = 0
        self._reversal_closing = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)
        if self._pending_target:
            self._rebalance(self._pending_target, bar.close.as_double())

    def _channel_bands(self, close: float, high: float, low: float) -> tuple[float, float] | None:
        self._channel_source.append(close)
        self._highs.append(high)
        self._lows.append(low)
        length = int(self.config.channel_length)
        mult = float(self.config.channel_mult)
        if self.config.channel_type == "KC":
            self._kc_ema.update_raw(close)
            self._kc_atr.update_raw(high, low, close)
            if not self._kc_ema.initialized or not self._kc_atr.initialized:
                return None
            mid = float(self._kc_ema.value)
            span = float(self._kc_atr.value) * mult
            return mid + span, mid - span
        self._bb_sma.update_raw(close)
        if not self._bb_sma.initialized or len(self._channel_source) < length:
            return None
        mid = float(self._bb_sma.value)
        dev = pstdev(list(self._channel_source)[-length:])
        return mid + mult * dev, mid - mult * dev

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)

        bands = self._channel_bands(close, high, low)
        if bands is None:
            self._prev_close = close
            return
        upper, lower = bands

        n_rise = int(self.config.no_of_rises)
        n_fall = int(self.config.no_of_falls)
        rising_closes = _rising(self._closes, n_rise)
        falling_closes = _falling(self._closes, n_fall)
        rising_volume = _rising(self._volumes, n_fall) if self.config.volume_confirm else False
        rising_volume_rise = _rising(self._volumes, n_rise) if self.config.volume_confirm else False

        if self.config.channel_confirm and self.config.volume_confirm:
            self._rise_triangle_ready = falling_closes and rising_volume and high > upper
            self._fall_triangle_ready = rising_closes and rising_volume_rise and low < lower
        elif self.config.channel_confirm:
            self._rise_triangle_ready = falling_closes and low < lower
            self._fall_triangle_ready = rising_closes and high > upper
        elif self.config.volume_confirm:
            self._rise_triangle_ready = falling_closes and rising_volume
            self._fall_triangle_ready = rising_closes and rising_volume_rise
        else:
            self._rise_triangle_ready = falling_closes
            self._fall_triangle_ready = rising_closes

        if self._prev_close is not None:
            if close > self._prev_close:
                self._rise_triangle_plotted = False
            if close < self._prev_close:
                self._fall_triangle_plotted = False
        self._prev_close = close

        if not trade:
            return

        if self._rise_triangle_ready and not self._rise_triangle_plotted and self.config.allow_long:
            self._sizing_blocked_target = 0
            self._pending_target = 1
            self._rise_triangle_plotted = True
            self._rise_triangle_ready = False

        if self._fall_triangle_ready and not self._fall_triangle_plotted and self.config.allow_short:
            self._sizing_blocked_target = 0
            self._pending_target = -1
            self._fall_triangle_plotted = True
            self._fall_triangle_ready = False

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
        """单根三角信号保留至成交；反手先确认旧仓及旧开仓单结束。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if (order.side != side or (desired == 1 and is_short) or (desired == -1 and is_long)) and not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            if self._reversal_closing:
                # 最新目标恢复当前方向时撤销本策略发起的反手平仓。
                for order in pending:
                    if order.is_reduce_only and not order.is_pending_cancel:
                        self.cancel_order(order)
                if pending:
                    return
                self._reversal_closing = False
            self._pending_target = 0
            return
        if pending:
            return
        if is_long or is_short:
            self._reversal_closing = True
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._reversal_closing = False
        if not self._enter(side, price):
            # 共享 sizing 已返回确定性拒绝；同一信号不得逐根自动重试。
            self._sizing_blocked_target = desired
            self._pending_target = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """按当前权益和实际未平仓、未成交开仓预留计算 V3 开仓量。"""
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
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="consecutive-bar-channel-reversal-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="consecutive-bar-channel-reversal-flip", instrument_id=str(self.config.instrument_id),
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
        self._volumes.clear()
        self._highs.clear()
        self._lows.clear()
        self._channel_source.clear()
        self._kc_ema.reset()
        self._kc_atr.reset()
        self._bb_sma.reset()
        self._rise_triangle_ready = False
        self._fall_triangle_ready = False
        self._rise_triangle_plotted = False
        self._fall_triangle_plotted = False
        self._prev_close = None
        self._pending_target = 0
        self._sizing_blocked_target = 0
        self._reversal_closing = False
