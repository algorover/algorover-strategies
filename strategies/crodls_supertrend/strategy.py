from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class SupertrendState:
    """Reproduce Pine v5 Supertrend direction with Wilder ATR smoothing."""

    def __init__(self, period: int, factor: float) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        if factor <= 0:
            raise ValueError("Supertrend factor must be positive")
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        """Update the state and return Pine direction, or None during warm-up."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        previous_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        basic_upper = middle + self.factor * self.atr
        basic_lower = middle - self.factor * self.atr
        if self.supertrend is None:
            self.upper_band = basic_upper
            self.lower_band = basic_lower
            self.supertrend = basic_upper
            self.direction = 1
            return self.direction

        assert self.upper_band is not None
        assert self.lower_band is not None
        assert previous_close is not None
        previous_upper = self.upper_band
        previous_lower = self.lower_band
        previous_supertrend = self.supertrend
        self.lower_band = (
            basic_lower
            if basic_lower > previous_lower or previous_close < previous_lower
            else previous_lower
        )
        self.upper_band = (
            basic_upper
            if basic_upper < previous_upper or previous_close > previous_upper
            else previous_upper
        )
        if previous_supertrend == previous_upper:
            self.direction = -1 if close > self.upper_band else 1
        else:
            self.direction = 1 if close < self.lower_band else -1
        self.supertrend = self.lower_band if self.direction == -1 else self.upper_band
        return self.direction

    def reset(self) -> None:
        """Clear all accumulated values."""
        self.__init__(self.period, self.factor)


class SignalState:
    """Track the EMA, signed volume momentum, and stochastic crossover state."""

    def __init__(
        self,
        ema_length: int,
        momentum_length: int,
        stoch_length: int,
        k_smoothing: int,
        d_length: int,
    ) -> None:
        self.ema_length = ema_length
        self.momentum_length = momentum_length
        self.stoch_length = stoch_length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.ema: float | None = None
        self.previous_close: float | None = None
        self.momentum_values: deque[float] = deque(maxlen=momentum_length)
        self.highs: deque[float] = deque(maxlen=stoch_length)
        self.lows: deque[float] = deque(maxlen=stoch_length)
        self.raw_k_values: deque[float] = deque(maxlen=k_smoothing)
        self.k_values: deque[float] = deque(maxlen=d_length)
        self.previous_k: float | None = None
        self.previous_d: float | None = None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[float, float, float, bool, bool] | None:
        """Return EMA, momentum, K, bullish cross, and bearish cross after warm-up."""
        if self.ema is None:
            self.ema = close
        else:
            alpha = 2.0 / (self.ema_length + 1.0)
            self.ema = alpha * close + (1.0 - alpha) * self.ema

        delta = 0.0 if self.previous_close is None else close - self.previous_close
        self.previous_close = close
        self.momentum_values.append(volume * delta)
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.stoch_length:
            return None

        highest = max(self.highs)
        lowest = min(self.lows)
        raw_k = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self.raw_k_values.append(raw_k)
        if len(self.raw_k_values) < self.k_smoothing:
            return None
        k = sum(self.raw_k_values) / self.k_smoothing
        self.k_values.append(k)
        if len(self.k_values) < self.d_length:
            self.previous_k = k
            return None

        d = sum(self.k_values) / self.d_length
        bullish_cross = (
            self.previous_k is not None
            and self.previous_d is not None
            and k > d
            and self.previous_k <= self.previous_d
        )
        bearish_cross = (
            self.previous_k is not None
            and self.previous_d is not None
            and d > k
            and self.previous_d <= self.previous_k
        )
        self.previous_k = k
        self.previous_d = d
        if len(self.momentum_values) < self.momentum_length:
            return None
        return self.ema, sum(self.momentum_values), k, bullish_cross, bearish_cross

    def reset(self) -> None:
        """Clear all accumulated values."""
        self.__init__(
            self.ema_length,
            self.momentum_length,
            self.stoch_length,
            self.k_smoothing,
            self.d_length,
        )


def signal_from_values(
    directions: tuple[int | None, int | None, int | None],
    *,
    open_price: float,
    ema: float,
    momentum: float,
    k: float,
    bullish_cross: bool,
    bearish_cross: bool,
) -> str | None:
    """Apply the original Pine boolean grouping and return a side when triggered."""
    first, second, third = directions
    uptrend = second == -1 and (first == -1 or third == -1)
    downtrend = second == 1 and (first == 1 or third == 1)
    if uptrend and open_price > ema and momentum > 0 and k < 30 and bullish_cross:
        return "LONG"
    if downtrend and open_price < ema and momentum < 0 and k > 70 and bearish_cross:
        return "SHORT"
    return None


class CrodlsSupertrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 362916 signal and execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period_1: PositiveInt = 12
    factor_1: PositiveFloat = 3.0
    atr_period_2: PositiveInt = 11
    factor_2: PositiveFloat = 2.0
    atr_period_3: PositiveInt = 10
    factor_3: PositiveFloat = 1.0
    ema_length: PositiveInt = 200
    momentum_length: PositiveInt = 13
    stoch_length: PositiveInt = 14
    stoch_k_smoothing: PositiveInt = 1
    stoch_d_length: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.32
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 14
    trade_start_ns: PositiveInt = 1


class CrodlsSupertrend(Strategy):
    """Trade FMZ 362916 signals and reverse the net position on opposite entries."""

    def __init__(self, config: CrodlsSupertrendConfig) -> None:
        super().__init__(config)
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrends = (
            SupertrendState(config.atr_period_1, config.factor_1),
            SupertrendState(config.atr_period_2, config.factor_2),
            SupertrendState(config.atr_period_3, config.factor_3),
        )
        self.signal_state = SignalState(
            config.ema_length,
            config.momentum_length,
            config.stoch_length,
            config.stoch_k_smoothing,
            config.stoch_d_length,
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
        directions = tuple(state.update(high, low, close) for state in self.supertrends)
        values = self.signal_state.update(
            high=high,
            low=low,
            close=close,
            volume=bar.volume.as_double(),
        )
        if allow_orders and self._holding_limit_reached():
            return
        if values is None:
            return
        ema, momentum, k, bullish_cross, bearish_cross = values
        signal = signal_from_values(
            directions,  # type: ignore[arg-type]
            open_price=bar.open.as_double(),
            ema=ema,
            momentum=momentum,
            k=k,
            bullish_cross=bullish_cross,
            bearish_cross=bearish_cross,
        )
        if allow_orders and signal is not None and not self._has_pending_orders():
            self._enter(signal, close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, signal: str, price: float) -> None:
        """Size the new target and close the actual opposite quantity in one order."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (signal == "LONG" and is_long) or (signal == "SHORT" and is_short):
            return
        if self._has_pending_orders():
            return
        reversing = (signal == "LONG" and is_short) or (signal == "SHORT" and is_long)
        closing_quantity = 0.0
        if reversing:
            closing_quantity = sum(float(position.quantity) for position in self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            ))
        quantity = self._qty(price, closing_quantity=closing_quantity)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if signal == "LONG" else OrderSide.SELL,
            quantity=quantity,
        ))

    def _qty(self, price: float, *, closing_quantity: float = 0.0):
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
            target_quantity = float(quantity)
            if closing_quantity:
                quantity = round_order_quantity(
                    raw_quantity=target_quantity + closing_quantity,
                    rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
                )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="crodls-supertrend", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="crodls-supertrend", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": float(quantity) * price * float(self.instrument.multiplier),
                     "target_actual_notional": minimums.actual_notional,
                     "target_quantity": target_quantity, "closing_quantity": closing_quantity,
                     "submitted_notional": float(quantity) * price * float(self.instrument.multiplier)},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        for state in self.supertrends:
            state.reset()
        self.signal_state.reset()
