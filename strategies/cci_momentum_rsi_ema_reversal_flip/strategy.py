from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta
from statistics import fmean

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def pine_cci(values: tuple[float, ...]) -> float:
    average = fmean(values)
    mean_deviation = fmean(abs(value - average) for value in values)
    if mean_deviation <= 1e-12:
        return 0.0
    return (values[-1] - average) / (0.015 * mean_deviation)


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self._period - 1) + value) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineEma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class CciMomentumRsiEmaReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    use_momentum: bool = False
    cci_momentum_length: PositiveInt = 10
    use_divergence: bool = True
    rsi_overbought: PositiveInt = 65
    rsi_oversold: PositiveInt = 35
    rsi_length: PositiveInt = 14
    ema_filter_length: PositiveInt = 100
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 120


class CciMomentumRsiEmaReversalFlip(Strategy):
    """CCI/Momentum zero-cross with RSI zone and EMA pullback filter flip.

    FMZ index 4653 (振荡指标交易策略Reverasal-Indicator-Strategy.md).
    Executable Pine: CCI cross up (default) with RSI oversold in last 4 bars and
    optional bullish RSI divergence; long only when ``close <= ema(100)``. Short
    symmetric with overbought and ``close >= ema(100)``. No brackets in source.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: CciMomentumRsiEmaReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        self.instrument: Instrument | None = None
        self._cci_window: deque[float] = deque(maxlen=int(config.cci_momentum_length))
        self._prev_cci: float | None = None
        self._prev_momentum: float | None = None
        self._rsi_up = _Rma(int(config.rsi_length))
        self._rsi_down = _Rma(int(config.rsi_length))
        self._rsi_history: deque[float] = deque(maxlen=4)
        self._ema_filter = _PineEma(int(config.ema_filter_length))
        self._close_history: deque[float] = deque(
            maxlen=int(config.cci_momentum_length) + 1
        )
        self._prev_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        long_sig, short_sig = signals
        if not long_sig and not short_sig:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        ema_val = self._ema_filter.update(close)
        if ema_val is None:
            return None

        cci_val = self._update_cci(close)
        momentum = self._update_momentum(close)
        rsi_val = self._update_rsi(close)
        if cci_val is None or momentum is None or rsi_val is None:
            return None

        oversold_ago = any(
            value <= float(self.config.rsi_oversold) for value in self._rsi_history
        )
        overbought_ago = any(
            value >= float(self.config.rsi_overbought) for value in self._rsi_history
        )

        if self.config.use_momentum:
            cross_up = (
                self._prev_momentum is not None
                and self._prev_momentum <= 0.0
                and momentum > 0.0
            )
            cross_down = (
                self._prev_momentum is not None
                and self._prev_momentum >= 0.0
                and momentum < 0.0
            )
        else:
            cross_up = (
                self._prev_cci is not None
                and self._prev_cci <= 0.0
                and cci_val > 0.0
            )
            cross_down = (
                self._prev_cci is not None
                and self._prev_cci >= 0.0
                and cci_val < 0.0
            )

        self._prev_cci = cci_val
        self._prev_momentum = momentum

        if not trade:
            return (False, False)

        rsi_list = list(self._rsi_history)
        bullish_div = len(rsi_list) >= 3 and rsi_list[-1] > rsi_list[-2] and rsi_list[-2] < rsi_list[-3]
        bearish_div = len(rsi_list) >= 3 and rsi_list[-1] < rsi_list[-2] and rsi_list[-2] > rsi_list[-3]

        long_entry = cross_up and oversold_ago
        short_entry = cross_down and overbought_ago
        if self.config.use_divergence:
            long_entry = long_entry and bullish_div
            short_entry = short_entry and bearish_div

        long_sig = long_entry and close <= ema_val
        short_sig = short_entry and close >= ema_val
        return long_sig, short_sig

    def _update_cci(self, close: float) -> float | None:
        self._cci_window.append(close)
        if len(self._cci_window) < int(self.config.cci_momentum_length):
            return None
        return pine_cci(tuple(self._cci_window))

    def _update_momentum(self, close: float) -> float | None:
        self._close_history.append(close)
        length = int(self.config.cci_momentum_length)
        if len(self._close_history) <= length:
            return None
        return close - self._close_history[0]

    def _update_rsi(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        up = self._rsi_up.update(max(change, 0.0))
        down = self._rsi_down.update(max(-change, 0.0))
        if up is None or down is None:
            return None
        if down == 0.0:
            rsi = 100.0
        elif up == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - 100.0 / (1.0 + up / down)
        self._rsi_history.append(rsi)
        return rsi

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="cci-momentum-rsi-ema-reversal-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-momentum-rsi-ema-reversal-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._cci_window.clear()
        self._prev_cci = None
        self._prev_momentum = None
        self._close_history.clear()
        self._rsi_up.reset()
        self._rsi_down.reset()
        self._rsi_history.clear()
        self._ema_filter.reset()
        self._prev_close = None

        return True
