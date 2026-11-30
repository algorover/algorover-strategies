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
    """Return the raw stochastic value, or no value for a flat range."""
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
    """Apply the source's sticky 123 reversal state transition."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def bill_williams_state(
    *,
    close: float,
    long_average: float,
    medium_average: float,
    short_average: float,
    previous: int,
) -> int:
    """Apply the source's sticky displaced-average hierarchy state."""
    if close < short_average < medium_average < long_average:
        return -1
    if close > short_average > medium_average > long_average:
        return 1
    return previous


def combined_signal(reversal: int, averages: int, *, trade_reverse: bool) -> int:
    """Return a direction only when both source strategy legs agree."""
    signal = reversal if reversal == averages else 0
    return -signal if trade_reverse else signal


class ComboTrendReversalMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    long_length: PositiveInt = 13
    medium_length: PositiveInt = 8
    short_length: PositiveInt = 5
    long_offset: PositiveInt = 8
    medium_offset: PositiveInt = 5
    short_offset: PositiveInt = 3
    trade_reverse: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 1


class ComboTrendReversalMovingAverageCrossover(Strategy):
    """FMZ 433540 combo of 123 reversal and displaced median-price averages.

    Each leg retains its last non-neutral state. The tradable signal is flat
    whenever the two retained states disagree, matching the Pine strategy.
    """

    def __init__(self, config: ComboTrendReversalMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(
            int(config.stochastic_period),
            int(config.long_length),
            int(config.medium_length),
            int(config.short_length),
            3,
        )
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stochastic: deque[float] = deque(
            maxlen=int(config.stochastic_k_smoothing),
        )
        self._fast_stochastic: deque[float] = deque(
            maxlen=int(config.stochastic_d_period),
        )
        self._long_averages: deque[float] = deque(maxlen=int(config.long_offset) + 1)
        self._medium_averages: deque[float] = deque(maxlen=int(config.medium_offset) + 1)
        self._short_averages: deque[float] = deque(maxlen=int(config.short_offset) + 1)
        self._reversal_state = 0
        self._averages_state = 0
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

        self._append_average(self._long_averages, int(self.config.long_length))
        self._append_average(self._medium_averages, int(self.config.medium_length))
        self._append_average(self._short_averages, int(self.config.short_length))

        period = int(self.config.stochastic_period)
        if len(self._closes) >= 3 and len(self._highs) >= period:
            raw = stochastic_value(
                close,
                tuple(list(self._highs)[-period:]),
                tuple(list(self._lows)[-period:]),
            )
            if raw is not None:
                self._raw_stochastic.append(raw)

        k_smoothing = int(self.config.stochastic_k_smoothing)
        if len(self._raw_stochastic) == k_smoothing:
            fast = sum(self._raw_stochastic) / k_smoothing
            self._fast_stochastic.append(fast)
            d_period = int(self.config.stochastic_d_period)
            if len(self._fast_stochastic) == d_period:
                slow = sum(self._fast_stochastic) / d_period
                self._reversal_state = reversal123_state(
                    (self._closes[-3], self._closes[-2], self._closes[-1]),
                    fast=fast,
                    slow=slow,
                    level=float(self.config.stochastic_level),
                    previous=self._reversal_state,
                )

        if self._averages_ready():
            self._averages_state = bill_williams_state(
                close=close,
                long_average=self._long_averages[0],
                medium_average=self._medium_averages[0],
                short_average=self._short_averages[0],
                previous=self._averages_state,
            )

        if not self._signal_ready():
            return None

        desired = combined_signal(
            self._reversal_state,
            self._averages_state,
            trade_reverse=self.config.trade_reverse,
        )
        self._desired = desired
        if trade:
            # 同一目标每根实时 bar 复查真实持仓，拒单后可重试。
            self._rebalance(desired, close)
        return desired

    def _append_average(self, output: deque[float], length: int) -> None:
        if len(self._closes) >= length:
            median_values = []
            for index in range(len(self._closes) - length, len(self._closes)):
                median_values.append((self._highs[index] + self._lows[index]) / 2.0)
            output.append(sum(median_values) / length)

    def _averages_ready(self) -> bool:
        return (
            len(self._long_averages) == int(self.config.long_offset) + 1
            and len(self._medium_averages) == int(self.config.medium_offset) + 1
            and len(self._short_averages) == int(self.config.short_offset) + 1
        )

    def _signal_ready(self) -> bool:
        return (
            len(self._fast_stochastic) == int(self.config.stochastic_d_period)
            and self._averages_ready()
        )

    def _rebalance(self, desired: int, close: float) -> None:
        """先撤冲突增仓，旧仓真实平掉后才受管开新仓。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        target_side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            stale = target_side is None or order.side != target_side or (desired == 1 and is_short) or (desired == -1 and is_long)
            if stale and (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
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
        """开放与在途委托去重，reduce-only 保护委托仍需等待。"""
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
        """按当前权益、持仓和未完成开仓单预留计算受管开仓量。"""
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
            # 快照不可用时禁止增仓；reduce-only 平仓仍独立执行。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="combo-trend-reversal-moving-average-crossover", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-trend-reversal-moving-average-crossover", instrument_id=str(self.config.instrument_id),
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
        self._raw_stochastic.clear()
        self._fast_stochastic.clear()
        self._long_averages.clear()
        self._medium_averages.clear()
        self._short_averages.clear()
        self._reversal_state = 0
        self._averages_state = 0
        self._desired = 0
