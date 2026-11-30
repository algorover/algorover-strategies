from __future__ import annotations

from collections import deque
from datetime import timedelta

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


class _SignalState:
    """Reproduce the persistent Pine states for both component signals."""

    def __init__(
        self,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        hlb_length: int,
        percent_shift: float,
        reverse: bool,
    ) -> None:
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.hlb_length = hlb_length
        self.percent_shift = percent_shift
        self.reverse = reverse
        self.closes: deque[float] = deque(maxlen=max(length, hlb_length * 2 - 1, 3))
        self.highs: deque[float] = deque(maxlen=length)
        self.lows: deque[float] = deque(maxlen=length)
        self.raw_k: deque[float] = deque(maxlen=k_smoothing)
        self.fast_k: deque[float] = deque(maxlen=d_length)
        self.first_sma: deque[float] = deque(maxlen=hlb_length)
        self.reversal_position = 0
        self.hlb_position = 0

    def update(self, high: float, low: float, close: float) -> int | None:
        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)

        fast = self._update_stochastic(close)
        tma = self._update_tma(close)
        if fast is None or tma is None or len(self.closes) < 3:
            return None

        slow = sum(self.fast_k) / self.d_length
        previous_two, previous = list(self.closes)[-3:-1]
        if previous_two < previous and close > previous and fast < slow and fast > self.level:
            self.reversal_position = 1
        elif previous_two > previous and close < previous and fast > slow and fast < self.level:
            self.reversal_position = -1

        shift = tma * self.percent_shift / 100.0
        if close > tma + shift:
            self.hlb_position = 1
        elif close < tma - shift:
            self.hlb_position = -1

        signal = 0
        if self.reversal_position == 1 and self.hlb_position == 1:
            signal = 1
        elif self.reversal_position == -1 and self.hlb_position == -1:
            signal = -1
        return -signal if self.reverse else signal

    def _update_stochastic(self, close: float) -> float | None:
        if len(self.highs) < self.length or len(self.lows) < self.length:
            return None
        highest = max(self.highs)
        lowest = min(self.lows)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self.raw_k.append(raw)
        if len(self.raw_k) < self.k_smoothing:
            return None
        fast = sum(self.raw_k) / self.k_smoothing
        self.fast_k.append(fast)
        if len(self.fast_k) < self.d_length:
            return None
        return fast

    def _update_tma(self, close: float) -> float | None:
        if len(self.closes) < self.hlb_length:
            return None
        recent = list(self.closes)[-self.hlb_length :]
        self.first_sma.append(sum(recent) / self.hlb_length)
        if len(self.first_sma) < self.hlb_length:
            return None
        return sum(self.first_sma) / self.hlb_length


class Combo123ReversalHighLowBandsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    hlb_length: PositiveInt = 14
    percent_shift: PositiveFloat = 1.0
    reverse: bool = False
    warmup_days: PositiveInt = 7


class Combo123ReversalHighLowBands(Strategy):
    """Combine persistent 123 reversal and triangular high-low-band states.

    FMZ strategy 438457 uses four-hour bars. A position is held only while both
    component states agree; disagreement closes any open position immediately.
    """

    def __init__(self, config: Combo123ReversalHighLowBandsConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            length=int(config.length),
            k_smoothing=int(config.k_smoothing),
            d_length=int(config.d_length),
            level=float(config.level),
            hlb_length=int(config.hlb_length),
            percent_shift=float(config.percent_shift),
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        if signal is not None:
            self._rebalance(signal, bar.close.as_double())

    def _advance(self, bar: Bar) -> int | None:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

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
                strategy_slug="combo-123-reversal-high-low-bands",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-high-low-bands",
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
