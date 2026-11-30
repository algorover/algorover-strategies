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


def _reversal_stance(
    *,
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
    previous_stance: int,
) -> int:
    """Return the sticky 123-reversal stance from one fully initialized bar."""
    if (
        close_two_bars_ago < previous_close
        and close > previous_close
        and fast < slow
        and fast > level
    ):
        return 1
    if (
        close_two_bars_ago > previous_close
        and close < previous_close
        and fast > slow
        and fast < level
    ):
        return -1
    return previous_stance


def _combine_stances(reversal_stance: int, mpvt_stance: int, trade_reverse: bool) -> int:
    """Return 1, -1, or 0; zero means the source strategy closes all positions."""
    signal = reversal_stance if reversal_stance == mpvt_stance else 0
    return -signal if trade_reverse else signal


class _ComboSignalState:
    """Maintain the Pine series state and return the combined signal for each bar."""

    def __init__(
        self,
        *,
        reversal_length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        pvt_level: float,
        pvt_scale: float,
        pvt_length: int,
        volume_scale: float,
        trade_reverse: bool,
    ) -> None:
        self.reversal_length = reversal_length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.pvt_level = pvt_level
        self.pvt_scale = pvt_scale
        self.pvt_length = pvt_length
        self.volume_scale = volume_scale
        self.trade_reverse = trade_reverse
        self.highs: deque[float] = deque(maxlen=reversal_length)
        self.lows: deque[float] = deque(maxlen=reversal_length)
        self.closes: deque[float] = deque(maxlen=3)
        self.raw_stochastics: deque[float | None] = deque(maxlen=k_smoothing)
        self.fast_stochastics: deque[float | None] = deque(maxlen=d_length)
        self.n_res_values: deque[float] = deque(maxlen=pvt_length)
        self.previous_ohlc4: float | None = None
        self.cumulative_pvt = 0.0
        self.reversal_stance = 0
        self.mpvt_stance = 0

    def update(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> int:
        """Advance both indicators and return the source-compatible position signal."""
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        raw_stochastic: float | None = None
        if len(self.highs) == self.reversal_length:
            lowest = min(self.lows)
            spread = max(self.highs) - lowest
            if spread > 0.0:
                raw_stochastic = 100.0 * (close - lowest) / spread
        self.raw_stochastics.append(raw_stochastic)

        fast: float | None = None
        if len(self.raw_stochastics) == self.k_smoothing and all(
            value is not None for value in self.raw_stochastics
        ):
            fast = sum(value for value in self.raw_stochastics if value is not None) / self.k_smoothing
        self.fast_stochastics.append(fast)

        if (
            fast is not None
            and len(self.fast_stochastics) == self.d_length
            and all(value is not None for value in self.fast_stochastics)
            and len(self.closes) == 3
        ):
            slow = sum(value for value in self.fast_stochastics if value is not None) / self.d_length
            self.reversal_stance = _reversal_stance(
                close_two_bars_ago=self.closes[0],
                previous_close=self.closes[1],
                close=self.closes[2],
                fast=fast,
                slow=slow,
                level=self.level,
                previous_stance=self.reversal_stance,
            )

        ohlc4 = (open_ + high + low + close) / 4.0
        if self.previous_ohlc4 is not None and self.previous_ohlc4 > 0.0:
            relative_volume = volume / self.volume_scale
            self.cumulative_pvt += (
                relative_volume * (ohlc4 - self.previous_ohlc4) / self.previous_ohlc4
            )
            n_res = self.pvt_level + self.pvt_scale * self.cumulative_pvt
            self.n_res_values.append(n_res)
            if len(self.n_res_values) == self.pvt_length:
                average = sum(self.n_res_values) / self.pvt_length
                if n_res > average:
                    self.mpvt_stance = 1
                elif n_res < average:
                    self.mpvt_stance = -1
        self.previous_ohlc4 = ohlc4

        return _combine_stances(
            self.reversal_stance,
            self.mpvt_stance,
            self.trade_reverse,
        )


class Combo123ReversalMpvtConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    pvt_level: float = 1.0
    pvt_scale: float = 1.0
    pvt_length: PositiveInt = 23
    volume_scale: PositiveFloat = 50000.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 2


class Combo123ReversalMpvt(Strategy):
    """Combine the sticky 123 reversal and modified price-volume trend signals.

    The implementation follows FMZ strategy 439980 on 15-minute bars. A position
    exists only while both component stances agree; disagreement closes the current
    position. Market sizing uses a configurable fraction of settlement balance.
    """

    def __init__(self, config: Combo123ReversalMpvtConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = self._new_signal_state()

    def _new_signal_state(self) -> _ComboSignalState:
        return _ComboSignalState(
            reversal_length=int(self.config.reversal_length),
            k_smoothing=int(self.config.k_smoothing),
            d_length=int(self.config.d_length),
            level=float(self.config.level),
            pvt_level=float(self.config.pvt_level),
            pvt_scale=float(self.config.pvt_scale),
            pvt_length=int(self.config.pvt_length),
            volume_scale=float(self.config.volume_scale),
            trade_reverse=self.config.trade_reverse,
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

    def _advance(self, bar: Bar) -> int:
        return self._signals.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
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
        if quantity is not None:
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
                strategy_slug="combo-123-reversal-mpvt",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-mpvt",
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
        self._signals = self._new_signal_state()
