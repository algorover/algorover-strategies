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


class Combo123ReversalFveConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 15
    stoch_k_smoothing: PositiveInt = 1
    stoch_d_length: PositiveInt = 3
    stoch_level: PositiveFloat = 50.0
    fve_period: PositiveInt = 18
    fve_factor: PositiveFloat = 0.6
    reverse: bool = False
    warmup_days: PositiveInt = 2


class _SignalState:
    """Replicate the persistent Pine signals using completed OHLCV bars."""

    def __init__(self, config: Combo123ReversalFveConfig) -> None:
        self.config = config
        stoch_window = int(config.stoch_length)
        self.highs: deque[float] = deque(maxlen=stoch_window)
        self.lows: deque[float] = deque(maxlen=stoch_window)
        self.closes: deque[float] = deque(maxlen=3)
        self.raw_stoch: deque[float] = deque(maxlen=int(config.stoch_k_smoothing))
        self.fast_stoch: deque[float] = deque(maxlen=int(config.stoch_d_length))
        self.volumes: deque[float] = deque(maxlen=int(config.fve_period))
        self.fve_values: deque[float] = deque(maxlen=3)
        self.previous_hlc3: float | None = None
        self.reversal_position = 0
        self.fve_position = 0
        self.fve_result = 0.0

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> int:
        """Return the source position signal: long, short, or flat."""
        self.highs.append(high)
        self.lows.append(low)
        previous_closes = tuple(self.closes)
        self.closes.append(close)

        fast = self._update_stochastic(close)
        if fast is not None:
            self.fast_stoch.append(fast)
        slow = (
            sum(self.fast_stoch) / len(self.fast_stoch)
            if len(self.fast_stoch) == int(self.config.stoch_d_length)
            else None
        )
        if len(previous_closes) >= 2 and fast is not None and slow is not None:
            older, previous = previous_closes[-2:]
            if older < previous and close > previous and fast < slow and fast > self.config.stoch_level:
                self.reversal_position = 1
            elif older > previous and close < previous and fast > slow and fast < self.config.stoch_level:
                self.reversal_position = -1

        self._update_fve(high=high, low=low, close=close, volume=volume)
        combined = 0
        if self.reversal_position == 1 and self.fve_position == 1:
            combined = 1
        elif self.reversal_position == -1 and self.fve_position == -1:
            combined = -1
        return -combined if self.config.reverse else combined

    def _update_stochastic(self, close: float) -> float | None:
        if len(self.highs) < int(self.config.stoch_length):
            return None
        highest = max(self.highs)
        lowest = min(self.lows)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self.raw_stoch.append(raw)
        if len(self.raw_stoch) < int(self.config.stoch_k_smoothing):
            return None
        return sum(self.raw_stoch) / len(self.raw_stoch)

    def _update_fve(self, *, high: float, low: float, close: float, volume: float) -> None:
        self.volumes.append(volume)
        hl2 = (high + low) / 2.0
        hlc3 = (high + low + close) / 3.0
        if self.previous_hlc3 is not None and len(self.volumes) == int(self.config.fve_period):
            money_flow = close - hl2 + hlc3 - self.previous_hlc3
            threshold = float(self.config.fve_factor) * close / 100.0
            signed_volume = volume if money_flow > threshold else -volume if money_flow < -threshold else 0.0
            average_volume = sum(self.volumes) / len(self.volumes)
            if average_volume != 0.0:
                self.fve_result += signed_volume / average_volume / int(self.config.fve_period) * 100.0
                self.fve_values.append(self.fve_result)
                if len(self.fve_values) == 3:
                    current, previous, older = self.fve_values[-1], self.fve_values[-2], self.fve_values[-3]
                    if current > previous and current > older:
                        self.fve_position = 1
                    elif current < previous and current < older:
                        self.fve_position = -1
        self.previous_hlc3 = hlc3

    def reset(self) -> None:
        self.__init__(self.config)


class Combo123ReversalFve(Strategy):
    """Combine the persistent 123 reversal and finite-volume-element signals.

    FMZ strategy 433099 enters only when both source sub-strategies agree and
    closes the entire position whenever they do not agree. The source has no
    stop-loss or take-profit orders.
    """

    def __init__(self, config: Combo123ReversalFveConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(config)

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

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        signal = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        if not trade:
            return signal
        self._cancel_stale_open_orders(signal)
        if self._has_pending():
            return signal

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return signal
        if signal == 1 and not is_long:
            if is_short:
                # 反手先平旧仓；下一根 bar 确认 flat 后再按真实敞口开仓。
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return signal
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signal == -1 and not is_short:
            if is_long:
                # 反手先平旧仓；下一根 bar 确认 flat 后再按真实敞口开仓。
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return signal
            self._enter(OrderSide.SELL, bar.close.as_double())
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
        if quantity is not None:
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
            emit_order_sizing_rejection(strategy_slug="combo-123-reversal-fve", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-fve", instrument_id=str(self.config.instrument_id),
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
        self._signals.reset()
