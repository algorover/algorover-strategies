from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class PineAtrState:
    """Reproduce Pine true range with either RMA or SMA smoothing."""

    def __init__(self, period: int, use_rma: bool) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        self.period = period
        self.use_rma = use_rma
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Consume one bar and return ATR, or None before the full seed window."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        self.true_ranges.append(true_range)
        if len(self.true_ranges) < self.period:
            return None
        if not self.use_rma:
            self.value = sum(self.true_ranges) / self.period
        elif self.value is None:
            self.value = sum(self.true_ranges) / self.period
        else:
            self.value = (self.value * (self.period - 1) + true_range) / self.period
        return self.value

    def reset(self) -> None:
        """Clear rolling state while preserving the configured calculation mode."""
        self.__init__(self.period, self.use_rma)


class PineSupertrendState:
    """Track the recursive bands and trend direction from the FMZ Pine source."""

    def __init__(self, period: int, multiplier: float, use_rma: bool = True) -> None:
        if multiplier <= 0:
            raise ValueError("ATR multiplier must be positive")
        self.atr = PineAtrState(period, use_rma)
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[int, bool, bool]:
        """Return `(trend, buy_signal, sell_signal)` after consuming one bar."""
        previous_close = self.atr.previous_close
        atr = self.atr.update(high, low, close)
        if atr is None:
            return self.trend, False, False

        source = (high + low) / 2.0
        raw_up = source - self.multiplier * atr
        raw_down = source + self.multiplier * atr
        previous_up = self.up if self.up is not None else raw_up
        previous_down = self.down if self.down is not None else raw_down
        if previous_close is not None and previous_close > previous_up:
            self.up = max(raw_up, previous_up)
        else:
            self.up = raw_up
        if previous_close is not None and previous_close < previous_down:
            self.down = min(raw_down, previous_down)
        else:
            self.down = raw_down

        previous_trend = self.trend
        if previous_trend == -1 and close > previous_down:
            self.trend = 1
        elif previous_trend == 1 and close < previous_up:
            self.trend = -1
        return self.trend, self.trend == 1 and previous_trend == -1, self.trend == -1 and previous_trend == 1

    def reset(self) -> None:
        """Clear all recursive values while preserving numeric parameters."""
        self.__init__(self.atr.period, self.multiplier, self.atr.use_rma)


class ConceptDualSupertrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 363807 dual SuperTrend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_multiplier: PositiveFloat = 2.0
    slow_multiplier: PositiveFloat = 3.0
    fast_period: PositiveInt = 10
    slow_period: PositiveInt = 10
    use_rma_atr: bool = True
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class ConceptDualSupertrendStrategy(Strategy):
    """Trade slow SuperTrend reversals while preserving both source indicators."""

    def __init__(self, config: ConceptDualSupertrendStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast = PineSupertrendState(
            config.fast_period,
            config.fast_multiplier,
            config.use_rma_atr,
        )
        self._target_side: OrderSide | None = None
        self.slow = PineSupertrendState(
            config.slow_period,
            config.slow_multiplier,
            config.use_rma_atr,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.fast.update(high, low, close)
        _, buy_signal, sell_signal = self.slow.update(high, low, close)
        if not allow_orders:
            return
        if buy_signal:
            self._target_side = OrderSide.BUY
        elif sell_signal:
            self._target_side = OrderSide.SELL
        self._rebalance(close)

    def _pending_orders(self) -> list:
        opened = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, price: float) -> None:
        """撤冲突开仓单并等确认；平旧仓后再用真实 flat 状态开新向。"""
        side = self._target_side
        if side is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        opposite_position = (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long)
        pending = self._pending_orders()
        for order in pending:
            if not order.is_reduce_only and (order.side != side or opposite_position) and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            self._target_side = None
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        try:
            quantity = self._qty(price)
        except RuntimeError:
            # 暂时的权益/订单快照故障不消耗单根反手信号，下一根继续检查真实状态。
            return
        if quantity is None:
            self._target_side = None
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))
        self._target_side = None

    def _qty(self, price: float):
        """按实时权益、持仓与在途开仓单计算受管订单量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross,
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
                strategy_slug="concept-dual-supertrend", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="concept-dual-supertrend", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self._target_side = None
