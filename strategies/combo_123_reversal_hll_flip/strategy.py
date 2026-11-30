from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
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


class Combo123ReversalHllFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    daily_lookback: PositiveInt = 1
    trade_reverse: bool = False
    warmup_days: PositiveInt = 90


class Combo123ReversalHllFlip(Strategy):
    """123 reversal combo with daily high/low lookback stance.

    FMZ index 5692 (高低位突破量化策略). Executable Pine combines Reversal123
    with ``security(..., \"D\", high/low[LookBack])`` sticky HLL; long when both
    == 1, short when both == -1, else ``strategy.close_all``. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; daily levels derived from UTC day
    aggregates on the signal stream.

    Review 2026-08-21: ``daily_lookback=N`` maps to Pine ``high[N]/low[N]`` on the
    daily series (``_completed_days[-N]``, not ``-(N+1)``).
    """

    def __init__(self, config: Combo123ReversalHllFlipConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.stochastic_period), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=3)
        self._raw_k: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_k: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._reversal_position = 0
        self._hll_position = 0
        self._current_day: datetime | None = None
        self._day_high = 0.0
        self._day_low = 0.0
        self._completed_days: deque[tuple[float, float]] = deque(
            maxlen=int(config.daily_lookback) + 1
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
        signal = self._advance(bar, trade=True)
        if signal is not None:
            self._rebalance(signal, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._update_daily_levels(bar, high, low)

        fast = self._update_stochastic(close)
        if fast is None or len(self._closes) < 3:
            return None
        slow = sum(self._fast_k) / len(self._fast_k)
        closes_tuple = tuple(self._closes)
        self._reversal_position = reversal123_state(
            (closes_tuple[-3], closes_tuple[-2], closes_tuple[-1]),
            fast=fast,
            slow=slow,
            level=float(self.config.stochastic_level),
            previous=self._reversal_position,
        )

        lookback = int(self.config.daily_lookback)
        if lookback == 0:
            lookback_high = self._day_high
            lookback_low = self._day_low
        else:
            if len(self._completed_days) < lookback:
                return None
            lookback_high = self._completed_days[-lookback][0]
            lookback_low = self._completed_days[-lookback][1]
        if close > lookback_low:
            self._hll_position = 1
        elif close < lookback_high:
            self._hll_position = -1

        signal = 0
        if self._reversal_position == 1 and self._hll_position == 1:
            signal = 1
        elif self._reversal_position == -1 and self._hll_position == -1:
            signal = -1

        if self.config.trade_reverse:
            if signal == 1:
                signal = -1
            elif signal == -1:
                signal = 1

        if not trade:
            return None
        return signal

    def _update_daily_levels(self, bar: Bar, high: float, low: float) -> None:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
        if self._current_day is None:
            self._current_day = ts
            self._day_high = high
            self._day_low = low
            return
        if ts != self._current_day:
            self._completed_days.append((self._day_high, self._day_low))
            self._current_day = ts
            self._day_high = high
            self._day_low = low
        else:
            self._day_high = max(self._day_high, high)
            self._day_low = min(self._day_low, low)

    def _update_stochastic(self, close: float) -> float | None:
        period = int(self.config.stochastic_period)
        if len(self._highs) < period or len(self._lows) < period:
            return None
        raw = stochastic_value(close, tuple(self._highs), tuple(self._lows))
        if raw is None:
            return None
        self._raw_k.append(raw)
        k_smooth = int(self.config.stochastic_k_smoothing)
        if len(self._raw_k) < k_smooth:
            return None
        fast = sum(self._raw_k) / k_smooth
        self._fast_k.append(fast)
        d_len = int(self.config.stochastic_d_period)
        if len(self._fast_k) < d_len:
            return None
        return fast

    def _rebalance(self, desired: int, close: float) -> None:
        """先处理过期增仓单，再按真实持仓收敛；保留在途 reduce-only 退出单。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        target_side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            # 归零、反向或旧仓尚未平掉时，原增仓单已不再符合目标。
            stale = (
                target_side is None
                or order.side != target_side
                or (desired == 1 and is_short)
                or (desired == -1 and is_long)
            )
            # SUBMITTED 虽处于 inflight，仍须主动撤销；仅跳过已撤销中或不可撤状态。
            cancellable = order.is_open or order.is_inflight or order.is_active_local
            if stale and cancellable and not order.is_pending_cancel:
                self.cancel_order(order)
        # 撤单异步完成；在任何旧委托仍待处理时不得追加开仓或重复平仓。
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
        """合并已开放和传输中的委托；同一订单只处理一次。"""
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
        """取得当前权益、持仓及挂单敞口，按受管资本比例计算开仓量。"""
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
            # 快照不可用时禁止开仓；已有持仓的 reduce-only 退出走上面的独立路径。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="combo-123-reversal-hll-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-hll-flip",
            instrument_id=str(self.config.instrument_id),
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
        self._reversal_position = 0
        self._hll_position = 0
        self._current_day = None
        self._completed_days.clear()
