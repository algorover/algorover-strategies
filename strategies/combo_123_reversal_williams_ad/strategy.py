from __future__ import annotations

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

def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and equal length")
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def williams_ad_state(wad: float, wad_ma: float, previous: int) -> int:
    if wad > wad_ma:
        return 1
    if wad < wad_ma:
        return -1
    return previous


class Combo123ReversalWilliamsAdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    williams_ad_length: PositiveInt = 14
    trade_reverse: bool = False
    warmup_days: PositiveInt = 60


class Combo123ReversalWilliamsAd(Strategy):
    """123 Reversal plus Smoothed Williams AD dual-confirmation stance.

    FMZ index 3272 (基于多指标验证的量化交易策略Quantitative-Trading-Strategy-with-Multi-Indicator-Confirmation.md).
    Long when Reversal123 and Williams AD both +1; short when both -1; flat otherwise.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-14: logic review — no executable deltas vs Pine combo block.
    """

    def __init__(self, config: Combo123ReversalWilliamsAdConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.stochastic_period), int(config.williams_ad_length), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._wad_history: deque[float] = deque(maxlen=int(config.williams_ad_length))
        self._wad = 0.0
        self._reversal_pos = 0
        self._wad_pos = 0
        self._desired = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            self.clock.utc_now() - timedelta(days=self.config.warmup_days),
            None,
            0,
            None,
            None,
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        if len(self._closes) < 3:
            return

        stoch_period = int(self.config.stochastic_period)
        if len(self._highs) >= stoch_period:
            highs_window = tuple(list(self._highs)[-stoch_period:])
            lows_window = tuple(list(self._lows)[-stoch_period:])
            raw = stochastic_value(close, highs_window, lows_window)
            if raw is not None:
                self._raw_stoch.append(raw)
            if self._raw_stoch:
                fast = sum(self._raw_stoch) / len(self._raw_stoch)
                self._fast_stoch.append(fast)
            d_period = int(self.config.stochastic_d_period)
            if len(self._fast_stoch) >= d_period:
                slow = sum(self._fast_stoch) / len(self._fast_stoch)
                fast_val = self._fast_stoch[-1]
                closes3 = (self._closes[-3], self._closes[-2], self._closes[-1])
                self._reversal_pos = reversal123_state(
                    closes3,
                    fast=fast_val,
                    slow=slow,
                    level=float(self.config.stochastic_level),
                    previous=self._reversal_pos,
                )

        prev_close = self._closes[-2]
        prev_low = self._lows[-2]
        prev_high = self._highs[-2]
        wad = self._wad
        if close > prev_close:
            wad = wad + close - prev_low
        elif close < prev_close:
            wad = wad + close - prev_high
        self._wad = wad
        self._wad_history.append(wad)
        wad_len = int(self.config.williams_ad_length)
        if len(self._wad_history) >= wad_len:
            wad_ma = sum(self._wad_history) / len(self._wad_history)
            self._wad_pos = williams_ad_state(wad, wad_ma, self._wad_pos)

        combined = 0
        if self._reversal_pos == 1 and self._wad_pos == 1:
            combined = 1
        elif self._reversal_pos == -1 and self._wad_pos == -1:
            combined = -1

        if self.config.trade_reverse and combined != 0:
            combined = -combined

        self._desired = combined
        if trade:
            self._rebalance(combined, close)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
                strategy_slug="combo-123-reversal-williams-ad", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-williams-ad", instrument_id=str(self.config.instrument_id),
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
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._wad_history.clear()
        self._wad = 0.0
        self._reversal_pos = 0
        self._wad_pos = 0
        self._desired = 0
