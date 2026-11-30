from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
        return None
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


def pfe_state(
    close: float,
    lag_close: float,
    segment_sum: float,
    *,
    ema_alpha: float,
    buy_band: float,
    sell_band: float,
    ema_prev: float | None,
    previous: int,
) -> tuple[int, float | None]:
    pfe = sqrt((close - lag_close) ** 2 + 100.0)
    c2c = segment_sum
    if c2c == 0.0:
        frac = 0.0
    else:
        ratio = (pfe / c2c) * 100.0
        frac = round(ratio) if close - lag_close > 0 else round(-ratio)
    if ema_prev is None:
        ema = frac
    else:
        ema = ema_alpha * frac + (1.0 - ema_alpha) * ema_prev
    if ema < sell_band:
        pos = -1
    elif ema > buy_band:
        pos = 1
    else:
        pos = previous
    return pos, ema


class Combo123ReversalPfeStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_stoch_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    pfe_length: PositiveInt = 9
    pfe_ema_length: PositiveInt = 5
    pfe_buy_band: float = 50.0
    pfe_sell_band: float = -50.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 30


class Combo123ReversalPfeStance(Strategy):
    """123 Reversal AND Polarized Fractal Efficiency sticky combo.

    FMZ index 3824 (Multi-factor-Reversal-Trading-Strategy.md). Pine ANDs
    Reversal123 with PFE bands; ``strategy.close_all`` when combined signal is 0.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: Combo123ReversalPfeStanceConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.reversal_stoch_period), int(config.pfe_length) + 2, 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._pfe_segments: deque[float] = deque(maxlen=int(config.pfe_length))
        self._reversal_pos = 0
        self._pfe_pos = 0
        self._pfe_ema: float | None = None
        self._desired = 0
        ema_len = int(config.pfe_ema_length)
        self._pfe_ema_alpha = 2.0 / (ema_len + 1.0)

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

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._closes[-1] if self._closes else None
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        if prev_close is not None:
            segment = sqrt((close - prev_close) ** 2 + 1.0)
            self._pfe_segments.append(segment)

        if len(self._closes) < 3:
            return

        stoch_period = int(self.config.reversal_stoch_period)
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

        pfe_len = int(self.config.pfe_length)
        if len(self._closes) > pfe_len and len(self._pfe_segments) >= pfe_len:
            lag_close = self._closes[-(pfe_len + 1)]
            segment_sum = sum(self._pfe_segments)
            self._pfe_pos, self._pfe_ema = pfe_state(
                close,
                lag_close,
                segment_sum,
                ema_alpha=self._pfe_ema_alpha,
                buy_band=float(self.config.pfe_buy_band),
                sell_band=float(self.config.pfe_sell_band),
                ema_prev=self._pfe_ema,
                previous=self._pfe_pos,
            )

        combined = 0
        if self._reversal_pos == 1 and self._pfe_pos == 1:
            combined = 1
        elif self._reversal_pos == -1 and self._pfe_pos == -1:
            combined = -1

        if self.config.trade_reverse and combined != 0:
            combined = -combined

        self._desired = combined
        if trade:
            self._rebalance(combined, close)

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
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
                strategy_slug="combo-123-reversal-pfe-stance", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-pfe-stance", instrument_id=str(self.config.instrument_id),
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
        self._pfe_segments.clear()
        self._reversal_pos = 0
        self._pfe_pos = 0
        self._pfe_ema = None
        self._desired = 0
