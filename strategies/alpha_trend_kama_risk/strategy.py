from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_above(current_x: float, current_y: float, previous_x: float, previous_y: float) -> bool:
    return current_x > current_y and previous_x <= previous_y


def _crossed_below(current_x: float, current_y: float, previous_x: float, previous_y: float) -> bool:
    return current_x < current_y and previous_x >= previous_y


class AlphaTrendKamaState:
    """Calculate AlphaTrend and the source's recursive KAMA on completed bars.

    ``update`` returns ``"BUY"``, ``"SELL"``, or ``None`` after storing the
    current values. Signals preserve all three source crossover alternatives.
    """

    def __init__(self, common_period: int, multiplier: float, kama_length: int, use_rsi: bool) -> None:
        if common_period <= 0 or kama_length <= 0:
            raise ValueError("indicator periods must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.common_period = common_period
        self.multiplier = multiplier
        self.kama_length = kama_length
        self.use_rsi = use_rsi
        self._true_ranges: deque[float] = deque(maxlen=common_period)
        self._positive_flows: deque[float] = deque(maxlen=common_period)
        self._negative_flows: deque[float] = deque(maxlen=common_period)
        self._closes: deque[float] = deque(maxlen=kama_length + 1)
        self._alpha_values: deque[float] = deque(maxlen=4)
        self._previous_close: float | None = None
        self._previous_typical: float | None = None
        self._previous_rsi_source: float | None = None
        self._rsi_gain: float | None = None
        self._rsi_loss: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._kama: float | None = None

    @property
    def alpha(self) -> float | None:
        """Return the latest AlphaTrend value when its inputs are ready."""
        return self._alpha_values[-1] if self._alpha_values else None

    @property
    def kama(self) -> float | None:
        """Return the latest recursive KAMA value when its lookback is ready."""
        return self._kama

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
        rsi_source: float | None = None,
    ) -> str | None:
        """Consume one completed OHLCV bar and return its crossover direction."""
        values = (high, low, close, volume)
        if not all(isfinite(value) for value in values) or high < low or volume < 0.0:
            raise ValueError("bar values must be finite and internally consistent")

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
        self._true_ranges.append(true_range)

        typical = (high + low + close) / 3.0
        raw_flow = typical * volume
        if self._previous_typical is None or typical == self._previous_typical:
            positive_flow, negative_flow = 0.0, 0.0
        elif typical > self._previous_typical:
            positive_flow, negative_flow = raw_flow, 0.0
        else:
            positive_flow, negative_flow = 0.0, raw_flow
        self._positive_flows.append(positive_flow)
        self._negative_flows.append(negative_flow)
        self._update_rsi(close if rsi_source is None else rsi_source)

        self._closes.append(close)
        previous_kama = self._kama
        current_kama = self._next_kama()
        current_alpha = self._next_alpha(high=high, low=low)
        signal = self._signal(current_kama=current_kama, previous_kama=previous_kama, current_alpha=current_alpha)

        if current_alpha is not None:
            self._alpha_values.append(current_alpha)
        self._kama = current_kama
        self._previous_close = close
        self._previous_typical = typical
        return signal

    def reset(self) -> None:
        """Reset all rolling values and recursive indicator state."""
        self.__init__(self.common_period, self.multiplier, self.kama_length, self.use_rsi)

    def _next_alpha(self, *, high: float, low: float) -> float | None:
        momentum_ready = self._rsi_gain is not None if self.use_rsi else len(self._positive_flows) == self.common_period
        if len(self._true_ranges) < self.common_period or not momentum_ready:
            return None
        atr = sum(self._true_ranges) / self.common_period
        up_trend = low - atr * self.multiplier
        down_trend = high + atr * self.multiplier
        previous_alpha = self._alpha_values[-1] if self._alpha_values else 0.0
        momentum = self._rsi_value() if self.use_rsi else self._mfi_value()
        return max(previous_alpha, up_trend) if momentum >= 50.0 else min(previous_alpha, down_trend)

    def _next_kama(self) -> float | None:
        if len(self._closes) < self.kama_length + 1:
            return None
        closes = tuple(self._closes)
        signal = abs(closes[-1] - closes[0])
        noise = sum(abs(closes[index] - closes[index - 1]) for index in range(1, len(closes)))
        efficiency_ratio = signal / noise if noise != 0.0 else 0.0
        smoothing = (efficiency_ratio * (0.666 - 0.0645) + 0.0645) ** 2
        previous = 0.0 if self._kama is None else self._kama
        return previous + smoothing * (closes[-1] - previous)

    def _signal(
        self,
        *,
        current_kama: float | None,
        previous_kama: float | None,
        current_alpha: float | None,
    ) -> str | None:
        if current_kama is None or previous_kama is None or current_alpha is None or len(self._alpha_values) < 3:
            return None
        previous_alpha = self._alpha_values[-1]
        alpha_two_bars_ago = self._alpha_values[-2]
        alpha_three_bars_ago = self._alpha_values[-3]
        cross_alpha_up = _crossed_above(current_kama, current_alpha, previous_kama, previous_alpha)
        cross_offset_up = _crossed_above(current_kama, alpha_two_bars_ago, previous_kama, alpha_three_bars_ago)
        cross_alpha_down = _crossed_below(current_kama, current_alpha, previous_kama, previous_alpha)
        cross_offset_down = _crossed_below(current_kama, alpha_two_bars_ago, previous_kama, alpha_three_bars_ago)
        if (cross_alpha_up and current_kama > alpha_two_bars_ago) or (
            cross_offset_up and current_kama > current_alpha
        ):
            return "BUY"
        if (cross_alpha_down and current_kama < alpha_two_bars_ago) or (
            cross_offset_down and current_kama < current_alpha
        ):
            return "SELL"
        return None

    def _update_rsi(self, source: float) -> None:
        if self._previous_rsi_source is None:
            self._previous_rsi_source = source
            return
        change = source - self._previous_rsi_source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._previous_rsi_source = source
        if self._rsi_gain is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) == self.common_period:
                self._rsi_gain = sum(self._rsi_seed_gains) / self.common_period
                self._rsi_loss = sum(self._rsi_seed_losses) / self.common_period
            return
        smoothing = self.common_period - 1
        self._rsi_gain = (self._rsi_gain * smoothing + gain) / self.common_period
        assert self._rsi_loss is not None
        self._rsi_loss = (self._rsi_loss * smoothing + loss) / self.common_period

    def _rsi_value(self) -> float:
        assert self._rsi_gain is not None
        assert self._rsi_loss is not None
        if self._rsi_loss == 0.0:
            return 100.0 if self._rsi_gain > 0.0 else 50.0
        relative_strength = self._rsi_gain / self._rsi_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _mfi_value(self) -> float:
        positive = sum(self._positive_flows)
        negative = sum(self._negative_flows)
        if negative == 0.0:
            return 100.0 if positive > 0.0 else 50.0
        ratio = positive / negative
        return 100.0 - 100.0 / (1.0 + ratio)


@dataclass
class PositionLifecycle:
    """Track the source's immediate direction state and one-shot profit target."""

    direction: str = "flat"
    entry_price: float | None = None
    partial_exit_price: float | None = None

    def apply_signal(self, signal: str, close: float, profit_target_pct: float) -> str | None:
        """Apply a direction signal and return an entry or reversal action."""
        target_direction = "long" if signal == "BUY" else "short"
        if self.direction == target_direction:
            return None
        action = f"REVERSE_{target_direction.upper()}" if self.direction != "flat" else f"ENTER_{target_direction.upper()}"
        self.direction = target_direction
        self.entry_price = close
        factor = 1.0 + profit_target_pct / 100.0 if target_direction == "long" else 1.0 - profit_target_pct / 100.0
        self.partial_exit_price = close * factor
        return action

    def partial_exit_side(self, *, high: float, low: float) -> OrderSide | None:
        """Return the reducing side once when the active profit target is touched."""
        if self.partial_exit_price is None:
            return None
        if self.direction == "long" and high >= self.partial_exit_price:
            self.partial_exit_price = None
            return OrderSide.SELL
        if self.direction == "short" and low <= self.partial_exit_price:
            self.partial_exit_price = None
            return OrderSide.BUY
        return None

    def reset(self) -> None:
        """Return the lifecycle to the source's initial flat state."""
        self.direction = "flat"
        self.entry_price = None
        self.partial_exit_price = None


class AlphaTrendKamaRiskConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ AlphaTrend and KAMA strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    multiplier: PositiveFloat = 1.0
    common_period: PositiveInt = 14
    kama_length: PositiveInt = 21
    profit_target_pct: PositiveFloat = 10.0
    use_rsi: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 3


class AlphaTrendKamaRisk(Strategy):
    """Trade KAMA crosses of AlphaTrend and take half profit at one target."""

    def __init__(self, config: AlphaTrendKamaRiskConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")
        required_bars = max(config.common_period + 1, config.kama_length + 2)
        required = config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.indicator = AlphaTrendKamaState(
            common_period=config.common_period,
            multiplier=float(config.multiplier),
            kama_length=config.kama_length,
            use_rsi=config.use_rsi,
        )
        self.lifecycle = PositionLifecycle()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_indicator(bar)
        close = bar.close.as_double()
        if signal is not None:
            action = self.lifecycle.apply_signal(signal, close, float(self.config.profit_target_pct))
            if action is not None:
                if action.startswith("REVERSE_"):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                side = OrderSide.BUY if action.endswith("LONG") else OrderSide.SELL
                self._enter(side, close)

        partial_side = self.lifecycle.partial_exit_side(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        )
        if partial_side is not None:
            expected_position = (
                self.portfolio.is_net_long(self.config.instrument_id)
                if partial_side == OrderSide.SELL
                else self.portfolio.is_net_short(self.config.instrument_id)
            )
            if expected_position:
                self._close_half(partial_side)

    def _update_indicator(self, bar: Bar) -> str | None:
        return self.indicator.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="alpha_trend_kama_risk", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="alpha_trend_kama_risk", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _close_half(self, side: OrderSide) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        for position in positions:
            raw_quantity = position.quantity.as_double() * 0.5
            try:
                quantity = self.instrument.make_qty(raw_quantity, round_down=True)
            except ValueError:
                self.log.warning(f"Partial exit quantity is below the instrument minimum: {raw_quantity}")
                continue
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            )
            self.submit_order(order, position_id=position.id)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        currency = self.instrument.settlement_currency
        balance = account.balance_total(currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {currency}")
            return None
        multiplier = float(self.instrument.multiplier)
        raw_quantity = balance.as_double() * float(self.config.order_fraction) / (price * multiplier)
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_quantity}")
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.indicator.reset()
        self.lifecycle.reset()

    def on_reset(self) -> None:
        self.indicator.reset()
        self.lifecycle.reset()
