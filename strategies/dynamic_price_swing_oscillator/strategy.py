from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _ema(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-compatible EMA value."""
    alpha = 2.0 / (period + 1.0)
    return value if previous is None else alpha * value + (1.0 - alpha) * previous


def _channel_signals(
    close: float,
    prior_high: float,
    prior_low: float,
    bullish: bool,
    bearish: bool,
) -> dict[str, bool]:
    """Return source-direction channel signals for the current close."""
    return {
        "buy": close <= prior_low and bullish,
        "sell": close >= prior_high and bearish,
    }


class _Rsi:
    """Wilder RSI state matching Pine v4 ``rsi(close, length)``."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous is None:
            self.previous = close
            return None
        change = close - self.previous
        self.previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period
        if self.average_loss == 0.0:
            return 100.0
        ratio = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + ratio)


STRATEGY_SLUG = "dynamic-price-swing-oscillator"


class DynamicPriceSwingOscillatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 5
    rsi_length: PositiveInt = 14
    fast_ema_length: PositiveInt = 12
    slow_ema_length: PositiveInt = 26
    trigger_mode: Literal["channel", "moving_average", "fibonacci"] = "channel"
    trade_direction: Literal[-1, 0, 1] = 0
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicPriceSwingOscillator(Strategy):
    """Dynamic Price Swing strategy ported from FMZ strategy 432968.

    The source uses one-minute bars and processes decisions on bar close. The
    default channel mode buys a lower-channel break only with a bullish RSI-DEMA
    trend and sells an upper-channel break only with a bearish trend. One net
    position is held at a time and exits use opposite signals or fixed stop and
    take-profit percentages from the average entry price.

    Managed runtime (Strategy Refactor V3): the legacy ``notional_fraction`` of the
    account balance maps to ``leverage`` x ``order_fraction`` of ``initial_capital``
    through the shared ``capital_fraction_decision`` with the Runtime exposure
    snapshot. A stop-loss or take-profit trigger cancels open orders and latches a
    reduce-only exit until flat with nothing pending.
    """

    _SMA_PERIODS = (5, 8, 13, 21, 34, 55, 89)

    def __init__(self, config: DynamicPriceSwingOscillatorConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        if config.trade_direction not in (-1, 0, 1):
            raise ValueError("trade_direction must be -1, 0, or 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(self._SMA_PERIODS[-1], int(config.lookback_period)) + 1
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._rsi = _Rsi(int(config.rsi_length))
        self._rsi_ema: float | None = None
        self._previous_rsi_ema: float | None = None
        self._fast_first: float | None = None
        self._fast_second: float | None = None
        self._slow_first: float | None = None
        self._slow_second: float | None = None
        self._previous_close: float | None = None
        self._atr_seed: deque[float] = deque(maxlen=int(config.lookback_period))
        self._atr_value: float | None = None
        self._entry_price: float | None = None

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
        signals = self._advance(bar)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and self._entry_price is None:
            self._entry_price = self._position_entry_price()
        risk_exit = (is_long and self._long_risk_exit(bar)) or (
            is_short and self._short_risk_exit(bar)
        )
        if self._exit_pending or risk_exit:
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if is_long or is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
                self._entry_price = None
            return
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if is_long:
            if signals["sell"]:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
            return
        if is_short:
            if signals["buy"]:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
            return

        direction = int(self.config.trade_direction)
        if signals["buy"] and direction > -1:
            self._enter(OrderSide.BUY, close)
            self._entry_price = close
        elif signals["sell"] and direction < 1:
            self._enter(OrderSide.SELL, close)
            self._entry_price = close

    def _advance(self, bar: Bar) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        lookback = int(self.config.lookback_period)

        previous_close = close if self._previous_close is None else self._previous_close
        true_range = max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close),
        )
        self._previous_close = close
        if self._atr_value is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == lookback:
                self._atr_value = sum(self._atr_seed) / lookback
        else:
            self._atr_value = (
                self._atr_value * (lookback - 1) + true_range
            ) / lookback

        prior_high = max(list(self._highs)[-lookback:]) if len(self._highs) >= lookback else None
        prior_low = min(list(self._lows)[-lookback:]) if len(self._lows) >= lookback else None
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        rsi_value = self._rsi.update(close)
        if rsi_value is None:
            return None
        self._previous_rsi_ema = self._rsi_ema
        self._rsi_ema = _ema(self._rsi_ema, rsi_value, int(self.config.rsi_length))
        self._fast_first = _ema(
            self._fast_first, self._rsi_ema, int(self.config.fast_ema_length)
        )
        self._fast_second = _ema(
            self._fast_second, self._fast_first, int(self.config.fast_ema_length)
        )
        self._slow_first = _ema(
            self._slow_first, self._rsi_ema, int(self.config.slow_ema_length)
        )
        self._slow_second = _ema(
            self._slow_second, self._slow_first, int(self.config.slow_ema_length)
        )
        if self._previous_rsi_ema is None or prior_high is None or prior_low is None:
            return None

        fast_dema = 2.0 * self._fast_first - self._fast_second
        slow_dema = 2.0 * self._slow_first - self._slow_second
        bullish = fast_dema > slow_dema and self._rsi_ema >= self._previous_rsi_ema
        bearish = fast_dema < slow_dema and self._rsi_ema <= self._previous_rsi_ema
        mode = self.config.trigger_mode
        if mode == "channel":
            return _channel_signals(close, prior_high, prior_low, bullish, bearish)

        averages = self._price_averages()
        if averages is None:
            return None
        high_average, low_average, center_average = averages
        if mode == "moving_average":
            return {"buy": low < low_average, "sell": high > high_average}
        if mode == "fibonacci":
            if self._atr_value is None:
                return None
            return {
                "buy": low < center_average - self._atr_value * 1.618,
                "sell": high > center_average + self._atr_value * 1.618,
            }
        raise ValueError(f"Unsupported trigger_mode: {mode}")

    def _price_averages(self) -> tuple[float, float, float] | None:
        if len(self._closes) < self._SMA_PERIODS[-1]:
            return None
        close_smas = [sum(list(self._closes)[-p:]) / p for p in self._SMA_PERIODS]
        high_smas = [sum(list(self._highs)[-p:]) / p for p in self._SMA_PERIODS]
        low_smas = [sum(list(self._lows)[-p:]) / p for p in self._SMA_PERIODS]
        center = sum(close_smas) / len(close_smas)
        high_average = sum(high_smas) / len(high_smas)
        low_average = sum(low_smas) / len(low_smas)
        return high_average, low_average, center

    def _long_risk_exit(self, bar: Bar) -> bool:
        entry = self._entry_price
        if entry is None or entry <= 0.0:
            return True  # unknown entry reference: exit rather than hold unprotected
        stop_pct = float(self.config.stop_loss_pct)
        target_pct = float(self.config.take_profit_pct)
        return (bar.low.as_double() * 100.0 <= entry * (100.0 - stop_pct)
                or bar.high.as_double() * 100.0 >= entry * (100.0 + target_pct))

    def _short_risk_exit(self, bar: Bar) -> bool:
        entry = self._entry_price
        if entry is None or entry <= 0.0:
            return True  # unknown entry reference: exit rather than hold unprotected
        stop_pct = float(self.config.stop_loss_pct)
        target_pct = float(self.config.take_profit_pct)
        return (bar.high.as_double() * 100.0 >= entry * (100.0 + stop_pct)
                or bar.low.as_double() * 100.0 <= entry * (100.0 - target_pct))

    def _position_entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        position = positions[0]
        return float(position.avg_px_open) if position.is_open else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._entry_price = None
