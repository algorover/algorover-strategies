from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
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


class ComboChannelMomentumMacdFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 4
    momentum_length: PositiveInt = 9
    macd_fast: PositiveInt = 9
    macd_slow: PositiveInt = 20
    macd_signal: PositiveInt = 7
    warmup_days: PositiveInt = 90


class ComboChannelMomentumMacdFlip(Strategy):
    """Concurrent channel breakout, momentum, and MACD delta entries.

    FMZ index 4131 (多策略整合量化交易系统Integrated-Multi-Strategy-Quantitative-Trading-System.md).
    Channel highest/lowest stop breakout, positive momentum acceleration, and MACD delta
    crossover entries run together; Harami pattern block has alerts only (no entries).
    Channel stop legs approximated with bar high/low breach; momentum legs fire on Pine
    mom0/mom1 sign filters (stop=high/low approximated as market on signal bar). Source
    ``period: 45m`` unsupported → ``1-HOUR-LAST-EXTERNAL``; lengths rescaled by 45/60.

    Changelog:
    - 2026-08-18: momentum leg — drop bogus high>=prev_close filter; Pine stop entries use
      mom sign only on signal bar (market approximation).
    """

    def __init__(self, config: ComboChannelMomentumMacdFlipConfig) -> None:
        super().__init__(config)
        self._desired = 0
        self._entry_order_id = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        ch_len = int(config.channel_length)
        mom_len = int(config.momentum_length)
        self._highs: deque[float] = deque(maxlen=ch_len + 1)
        self._lows: deque[float] = deque(maxlen=ch_len + 1)
        self._closes: deque[float] = deque(maxlen=mom_len + 2)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._prev_delta: float | None = None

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
        signals = self._advance(bar, trade=True)
        if signals is not None:
            long_sig, short_sig = signals
            if long_sig:
                self._desired = 1
            elif short_sig:
                self._desired = -1
        if self._desired:
            self._rebalance(self._desired, bar.close.as_double())
            # 增仓委托必须结束；必要的 reduce-only 保护单不延长已完成入场目标。
            pending_openings = any(not order.is_reduce_only for order in self._pending_orders())
            if not pending_openings and (
                self._desired == 1 and self.portfolio.is_net_long(self.config.instrument_id)
                or self._desired == -1 and self.portfolio.is_net_short(self.config.instrument_id)
            ):
                self._desired = 0

    def on_order_filled(self, event: OrderFilled) -> None:
        """本策略增仓单一旦成交，清除事件目标，避免后续无信号时再开仓。"""
        if event.client_order_id != self._entry_order_id:
            return
        self._entry_order_id = None
        if (self._desired == 1 and event.order_side == OrderSide.BUY
                or self._desired == -1 and event.order_side == OrderSide.SELL):
            self._desired = 0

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        ch_len = int(self.config.channel_length)
        mom_len = int(self.config.momentum_length)
        if len(self._closes) < mom_len + 2 or len(self._highs) < ch_len + 1:
            return None
        prior_highs = list(self._highs)[-ch_len - 1:-1]
        prior_lows = list(self._lows)[-ch_len - 1:-1]
        up_bound = max(prior_highs)
        down_bound = min(prior_lows)
        closes = list(self._closes)
        mom0 = closes[-1] - closes[-1 - mom_len]
        mom1 = mom0 - (closes[-2] - closes[-2 - mom_len])
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            return None
        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None
        delta = macd - float(self._macd_signal.value)
        prev_delta = self._prev_delta
        self._prev_delta = delta
        if prev_delta is None:
            return None
        ch_long = high >= up_bound
        ch_short = low <= down_bound
        mom_long = mom0 > 0.0 and mom1 > 0.0
        mom_short = mom0 < 0.0 and mom1 < 0.0
        macd_long = prev_delta <= 0.0 and delta > 0.0
        macd_short = prev_delta >= 0.0 and delta < 0.0
        long_sig = ch_long or mom_long or macd_long
        short_sig = ch_short or mom_short or macd_short
        if not trade:
            return None
        return long_sig, short_sig

    def _pending_orders(self) -> list:
        """合并开放与在途委托；原始订单对象只处理一次。"""
        trade_id = self.config.instrument_id
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self.submit_order(order)

    def _qty(self, price: float):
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
                strategy_slug="combo-channel-momentum-macd-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-channel-momentum-macd-flip", instrument_id=str(self.config.instrument_id),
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
        self._desired = 0
        self._entry_order_id = None
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._prev_delta = None
