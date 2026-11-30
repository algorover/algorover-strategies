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
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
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


def stat_vol_state(
    closes: tuple[float, ...],
    highs: tuple[float, ...],
    lows: tuple[float, ...],
    *,
    top_band: float,
    low_band: float,
    previous: int,
) -> tuple[int, float]:
    x_max_c = max(closes)
    x_max_h = max(highs)
    x_min_c = min(closes)
    x_min_l = min(lows)
    length = len(closes)
    sqr_time = math.sqrt(253 / length)
    vol = (
        (0.6 * math.log(x_max_c / x_min_c) * sqr_time)
        + (0.6 * math.log(x_max_h / x_min_l) * sqr_time)
    ) * 0.5
    n_res = 0.0 if vol < 0 else (2.99 if vol > 2.99 else vol)
    if n_res > top_band:
        return 1, n_res
    if n_res < low_band:
        return -1, n_res
    return previous, n_res


def combined_signal(reversal_state: int, volatility_state: int, *, reverse: bool) -> int:
    signal = reversal_state if reversal_state == volatility_state else 0
    return -signal if reverse and signal != 0 else signal


class Combo123ReversalStatVolStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    volatility_length: PositiveInt = 30
    volatility_top_band: PositiveFloat = 0.005
    volatility_low_band: PositiveFloat = 0.0016
    trade_reverse: bool = False
    warmup_days: PositiveInt = 7


class Combo123ReversalStatVolStance(Strategy):
    """Combine sticky 123 reversal with extreme-value statistical volatility.

    FMZ index 5377 (趋势反转波动率联合策略Trend-Reversal-Volatility-Combination-Strategy.md).
    Trades only when both component states agree; closes on disagreement. Source
    ``period: 1h`` maps to ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-21: initial port.
    Changelog 2026-08-21 review: update 123 and stat-vol sticky states independently.
    """

    def __init__(self, config: Combo123ReversalStatVolStanceConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        if config.volatility_low_band >= config.volatility_top_band:
            raise ValueError("volatility_low_band must be less than volatility_top_band")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.stochastic_period), int(config.volatility_length), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._reversal_state = 0
        self._volatility_state = 0
        self._desired = 0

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        stochastic_period = int(self.config.stochastic_period)
        volatility_length = int(self.config.volatility_length)

        if len(self._highs) >= stochastic_period and len(self._closes) >= 3:
            raw = stochastic_value(
                close,
                tuple(list(self._highs)[-stochastic_period:]),
                tuple(list(self._lows)[-stochastic_period:]),
            )
            if raw is not None:
                self._raw_stoch.append(raw)
            if len(self._raw_stoch) >= int(self.config.stochastic_k_smoothing):
                fast = sum(self._raw_stoch) / len(self._raw_stoch)
                self._fast_stoch.append(fast)
                if len(self._fast_stoch) >= int(self.config.stochastic_d_period):
                    slow = sum(self._fast_stoch) / len(self._fast_stoch)
                    self._reversal_state = reversal123_state(
                        (self._closes[-3], self._closes[-2], self._closes[-1]),
                        fast=fast,
                        slow=slow,
                        level=float(self.config.stochastic_level),
                        previous=self._reversal_state,
                    )

        if len(self._highs) >= volatility_length:
            self._volatility_state, _ = stat_vol_state(
                tuple(list(self._closes)[-volatility_length:]),
                tuple(list(self._highs)[-volatility_length:]),
                tuple(list(self._lows)[-volatility_length:]),
                top_band=float(self.config.volatility_top_band),
                low_band=float(self.config.volatility_low_band),
                previous=self._volatility_state,
            )

        desired = combined_signal(
            self._reversal_state,
            self._volatility_state,
            reverse=self.config.trade_reverse,
        )
        self._desired = desired
        # 持续信号也按真实持仓收敛；拒单或异步撤单后可在下一根 bar 重试。
        if trade:
            self._rebalance(desired, close)
        return desired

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
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
                strategy_slug="combo-123-reversal-stat-vol-stance", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-stat-vol-stance", instrument_id=str(self.config.instrument_id),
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
        self._reversal_state = 0
        self._volatility_state = 0
        self._desired = 0
