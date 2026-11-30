from __future__ import annotations

from collections import deque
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


def position_action(signal: str, *, is_long: bool, is_short: bool) -> str | None:
    """Map a confirmed direction and net position to an entry or reversal action."""
    if signal == "BUY" and not is_long:
        return "REVERSE_LONG" if is_short else "ENTER_LONG"
    if signal == "SELL" and not is_short:
        return "REVERSE_SHORT" if is_long else "ENTER_SHORT"
    return None


class AlphaTrendState:
    """Calculate completed-bar AlphaTrend values and executable cross signals.

    ``update`` returns ``"BUY"``, ``"SELL"``, or ``None``. The first cross in
    each direction is intentionally suppressed to match the source strategy's
    ``barssince`` confirmation conditions.
    """

    def __init__(self, common_period: int, multiplier: float, use_rsi: bool) -> None:
        if common_period <= 0:
            raise ValueError("common_period must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.common_period = common_period
        self.multiplier = multiplier
        self.use_rsi = use_rsi
        self._true_ranges: deque[float] = deque(maxlen=common_period)
        self._positive_flows: deque[float] = deque(maxlen=common_period)
        self._negative_flows: deque[float] = deque(maxlen=common_period)
        self._alpha_values: deque[float] = deque(maxlen=4)
        self._previous_close: float | None = None
        self._previous_typical: float | None = None
        self._previous_rsi_source: float | None = None
        self._rsi_gain: float | None = None
        self._rsi_loss: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._bar_index = -1
        self._last_buy_index: int | None = None
        self._last_sell_index: int | None = None

    @property
    def initialized(self) -> bool:
        """Return whether ATR and the selected momentum input are ready."""
        momentum_ready = self._rsi_gain is not None if self.use_rsi else len(self._positive_flows) == self.common_period
        return len(self._true_ranges) == self.common_period and momentum_ready

    @property
    def value(self) -> float | None:
        """Return the latest AlphaTrend value, if one has been calculated."""
        return self._alpha_values[-1] if self._alpha_values else None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
        rsi_source: float | None = None,
    ) -> str | None:
        """Consume one completed bar and return its confirmed trade direction."""
        values = (high, low, close, volume)
        if not all(isfinite(value) for value in values) or high < low or volume < 0.0:
            raise ValueError("bar values must be finite and internally consistent")

        self._bar_index += 1
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._true_ranges.append(true_range)

        typical = (high + low + close) / 3.0
        raw_flow = typical * volume
        if self._previous_typical is None or typical == self._previous_typical:
            positive_flow = 0.0
            negative_flow = 0.0
        elif typical > self._previous_typical:
            positive_flow = raw_flow
            negative_flow = 0.0
        else:
            positive_flow = 0.0
            negative_flow = raw_flow
        self._positive_flows.append(positive_flow)
        self._negative_flows.append(negative_flow)

        selected_source = close if rsi_source is None else rsi_source
        self._update_rsi(selected_source)
        self._previous_close = close
        self._previous_typical = typical

        if not self.initialized:
            return None

        atr = sum(self._true_ranges) / self.common_period
        up_trend = low - atr * self.multiplier
        down_trend = high + atr * self.multiplier
        previous_alpha = self._alpha_values[-1] if self._alpha_values else 0.0
        momentum = self._rsi_value() if self.use_rsi else self._mfi_value()
        alpha = max(previous_alpha, up_trend) if momentum >= 50.0 else min(previous_alpha, down_trend)

        buy_cross = False
        sell_cross = False
        if len(self._alpha_values) >= 3:
            alpha_two_bars_ago = self._alpha_values[-2]
            alpha_three_bars_ago = self._alpha_values[-3]
            buy_cross = alpha > alpha_two_bars_ago and previous_alpha <= alpha_three_bars_ago
            sell_cross = alpha < alpha_two_bars_ago and previous_alpha >= alpha_three_bars_ago

        signal = self._confirmed_signal(buy_cross=buy_cross, sell_cross=sell_cross)
        self._alpha_values.append(alpha)
        return signal

    def reset(self) -> None:
        """Reset every rolling calculation and signal-history field."""
        self.__init__(self.common_period, self.multiplier, self.use_rsi)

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

    def _confirmed_signal(self, *, buy_cross: bool, sell_cross: bool) -> str | None:
        signal = None
        if buy_cross:
            if self._last_buy_index is not None and self._last_sell_index is not None:
                previous_buy_distance = self._bar_index - self._last_buy_index - 1
                sell_distance = self._bar_index - self._last_sell_index
                if previous_buy_distance > sell_distance:
                    signal = "BUY"
            self._last_buy_index = self._bar_index
        elif sell_cross:
            if self._last_sell_index is not None and self._last_buy_index is not None:
                previous_sell_distance = self._bar_index - self._last_sell_index - 1
                buy_distance = self._bar_index - self._last_buy_index
                if previous_sell_distance > buy_distance:
                    signal = "SELL"
            self._last_sell_index = self._bar_index
        return signal


class AlphaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ AlphaTrend strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    multiplier: PositiveFloat = 1.0
    common_period: PositiveInt = 8
    show_signals: bool = True
    use_rsi: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 21


class AlphaTrend(Strategy):
    """Trade AlphaTrend two-bar-offset crosses on completed source bars."""

    def __init__(self, config: AlphaTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")
        required = config.bar_type.spec.timedelta * (config.common_period + 3)
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.indicator = AlphaTrendState(
            common_period=config.common_period,
            multiplier=float(config.multiplier),
            use_rsi=config.use_rsi,
        )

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
        if signal is None or not self.config.show_signals or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        action = position_action(signal, is_long=is_long, is_short=is_short)
        if action == "REVERSE_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif action == "ENTER_LONG":
            self._enter(OrderSide.BUY, close)
        elif action == "REVERSE_SHORT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
        elif action == "ENTER_SHORT":
            self._enter(OrderSide.SELL, close)

    def _update_indicator(self, bar: Bar) -> str | None:
        return self.indicator.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
            emit_order_sizing_rejection(strategy_slug="alpha_trend", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="alpha_trend", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        currency = self.instrument.settlement_currency
        free = account.balance_free(currency)
        total = account.balance_total(currency)
        balance = free if free is not None else total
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

    def on_reset(self) -> None:
        self.indicator.reset()
