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
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class _ComboSignals:
    """Translate the Pine series assignments into deterministic bar updates."""

    def __init__(
        self,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        pattern: int,
        reverse: bool,
    ) -> None:
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.pattern = pattern
        self.reverse = reverse
        self.closes: deque[float] = deque(maxlen=max(length, 3))
        self.highs: deque[float] = deque(maxlen=max(length, pattern * 2 + 2))
        self.lows: deque[float] = deque(maxlen=max(length, pattern * 2 + 2))
        self.raw_k: deque[float] = deque(maxlen=k_smoothing)
        self.fast_k: deque[float] = deque(maxlen=d_length)
        self.reversal_position = 0
        self.fco_position = 0
        self.upper_fractal = 0.0
        self.lower_fractal = 0.0

    def update(self, high: float, low: float, close: float) -> int | None:
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        fast = self._update_stochastic(close)
        slow = None
        if fast is not None:
            self.fast_k.append(fast)
            if len(self.fast_k) == self.d_length:
                slow = sum(self.fast_k) / self.d_length

        if fast is not None and slow is not None and len(self.closes) >= 3:
            prior_two, prior, current = list(self.closes)[-3:]
            if prior_two < prior and current > prior and fast < slow and fast > self.level:
                self.reversal_position = 1
            elif prior_two > prior and current < prior and fast > slow and fast < self.level:
                self.reversal_position = -1

        upper = self._fractal(self.highs, upward=True)
        lower = self._fractal(self.lows, upward=False)
        if upper is not None:
            next_upper = upper
            next_lower = self.lower_fractal if lower is None else lower
            if next_upper != self.upper_fractal:
                self.fco_position = 1
            elif next_lower != self.lower_fractal:
                self.fco_position = -1
            self.upper_fractal = next_upper
            self.lower_fractal = next_lower

        if fast is None or slow is None or upper is None:
            return None
        signal = 0
        if self.reversal_position == 1 and self.fco_position == 1:
            signal = 1
        elif self.reversal_position == -1 and self.fco_position == -1:
            signal = -1
        return -signal if self.reverse else signal

    def _update_stochastic(self, close: float) -> float | None:
        if len(self.highs) < self.length or len(self.lows) < self.length:
            return None
        recent_highs = list(self.highs)[-self.length :]
        recent_lows = list(self.lows)[-self.length :]
        highest = max(recent_highs)
        lowest = min(recent_lows)
        value = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self.raw_k.append(value)
        if len(self.raw_k) < self.k_smoothing:
            return None
        return sum(self.raw_k) / self.k_smoothing

    def _fractal(self, values: deque[float], *, upward: bool) -> float | None:
        required = self.pattern * 2 + 2
        if len(values) < required:
            return None
        series = list(values)

        def at(offset: int) -> float:
            return series[-1 - offset]

        left_ok = all(
            at(index) < at(index + 1) if upward else at(index) > at(index + 1)
            for index in range(1, self.pattern + 1)
        )
        right_ok = all(
            at(index) < at(index - 1) if upward else at(index) > at(index - 1)
            for index in range(self.pattern + 2, self.pattern * 2 + 2)
        )
        if left_ok and right_ok:
            return at(self.pattern + 1)
        return self.upper_fractal if upward else self.lower_fractal


class Combo123ReversalFractalChaosOscillatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 15
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveInt = 50
    pattern: PositiveInt = 1
    reverse: bool = False
    warmup_days: PositiveInt = 2


class Combo123ReversalFractalChaosOscillator(Strategy):
    """Trade only when the persistent 123 Reversal and FCO states agree.

    The implementation preserves FMZ strategy 430887, including its one-hour
    bars, stateful signals, optional direction reversal, and opposite-entry
    position flips. The source does not define stop-loss or take-profit exits.
    """

    def __init__(self, config: Combo123ReversalFractalChaosOscillatorConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = self._new_signals()

    def _new_signals(self) -> _ComboSignals:
        return _ComboSignals(
            length=int(self.config.length),
            k_smoothing=int(self.config.k_smoothing),
            d_length=int(self.config.d_length),
            level=float(self.config.level),
            pattern=int(self.config.pattern),
            reverse=bool(self.config.reverse),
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
        if signal == 0 or signal is None:
            return
        self._cancel_stale_open_orders(signal)
        if self._has_pending():
            return
        instrument_id = self.config.instrument_id
        if signal == 1 and not self.portfolio.is_net_long(instrument_id):
            if self.portfolio.is_net_short(instrument_id):
                # 反手先平旧仓；下一根 bar 确认 flat 后再按真实敞口开仓。
                self.close_all_positions(instrument_id, reduce_only=True)
                return
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signal == -1 and not self.portfolio.is_net_short(instrument_id):
            if self.portfolio.is_net_long(instrument_id):
                # 反手先平旧仓；下一根 bar 确认 flat 后再按真实敞口开仓。
                self.close_all_positions(instrument_id, reduce_only=True)
                return
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        signal = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _cancel_stale_open_orders(self, desired: int) -> None:
        """目标归零、变向或仍有反向旧仓时，只撤过期增仓委托。"""
        trade_id = self.config.instrument_id
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        opposite = (desired == 1 and self.portfolio.is_net_short(trade_id)) or (
            desired == -1 and self.portfolio.is_net_long(trade_id)
        )
        open_orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        for order in {id(order): order for order in (*open_orders, *inflight)}.values():
            if order.is_reduce_only:
                continue
            if (side is None or order.side != side or opposite) and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)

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
        """通过共享 V3 sizing 计算开仓量，显式计入当前持仓和挂单暴露。"""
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
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="combo-123-reversal-fractal-chaos-oscillator", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-fractal-chaos-oscillator", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(),
                     "actual_notional": minimums.actual_notional,
                     "current_gross_exposure": decision.current_gross_exposure,
                     "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = self._new_signals()
