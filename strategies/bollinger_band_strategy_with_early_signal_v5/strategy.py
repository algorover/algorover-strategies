from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Any

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BollingerBandEarlySignalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ early-signal Bollinger strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 3.0
    stop_buffer_fraction: PositiveFloat = 0.05
    warmup_days: PositiveInt = 3
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class BollingerBandEarlySignalStrategy(Strategy):
    """Trade persistent breakouts of levels captured two bars earlier.

    The implementation calculates the source EMA basis and population standard
    deviation directly so its band values follow the Pine calculations. A band
    breach two bars ago captures that bar's opposing extreme. The captured level
    remains active until a later breach replaces it, exactly as the source uses
    persistent variables.
    """

    def __init__(self, config: BollingerBandEarlySignalStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.length)
        self._ready_bars: deque[tuple[float, float, float, float, float]] = deque(maxlen=3)
        self._ema: float | None = None
        self._upper_cross_low: float | None = None
        self._lower_cross_high: float | None = None
        self._stop_order: Any | None = None
        self._take_profit_order: Any | None = None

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
            self._update_from_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._update_from_bar(bar)
        if not long_signal and not short_signal:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        # Pine executes the long block first and the short block second.
        if long_signal:
            self._submit_entry(OrderSide.BUY, high, low, close)
        if short_signal:
            self._submit_entry(OrderSide.SELL, high, low, close)

    def _update_from_bar(self, bar: Bar) -> tuple[bool, bool]:
        return self._update_values(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _update_values(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Update indicator state and return ``(long_signal, short_signal)``."""

        bands = self._update_bands(close)
        if bands is None:
            return False, False

        upper, lower = bands
        self._ready_bars.append((high, low, close, upper, lower))
        if len(self._ready_bars) < 3:
            return False, False

        _, two_ago_low, two_ago_close, two_ago_upper, two_ago_lower = self._ready_bars[0]
        two_ago_high = self._ready_bars[0][0]
        if two_ago_close > two_ago_upper:
            self._upper_cross_low = two_ago_low
        if two_ago_close < two_ago_lower:
            self._lower_cross_high = two_ago_high

        long_signal = self._lower_cross_high is not None and high > self._lower_cross_high
        short_signal = self._upper_cross_low is not None and low < self._upper_cross_low
        return long_signal, short_signal

    def _update_bands(self, close: float) -> tuple[float, float] | None:
        """Return the current EMA-centered bands after sufficient samples."""

        if self._ema is None:
            self._ema = close
        else:
            alpha = 2.0 / (self.config.length + 1.0)
            self._ema = alpha * close + (1.0 - alpha) * self._ema

        self._closes.append(close)
        if len(self._closes) < self.config.length:
            return None

        mean = sum(self._closes) / self.config.length
        variance = sum((value - mean) ** 2 for value in self._closes) / self.config.length
        deviation = self.config.multiplier * sqrt(variance)
        return self._ema + deviation, self._ema - deviation

    @staticmethod
    def _exit_prices(
        side: OrderSide,
        high: float,
        low: float,
        close: float,
        stop_buffer_fraction: float,
        risk_reward_ratio: float,
    ) -> tuple[float, float]:
        """Return ``(stop_loss, take_profit)`` using the source bar formulas."""

        bar_range = high - low
        if side == OrderSide.BUY:
            stop_loss = low - bar_range * stop_buffer_fraction
            take_profit = close + (close - stop_loss) * risk_reward_ratio
        else:
            stop_loss = high + bar_range * stop_buffer_fraction
            take_profit = close - (stop_loss - close) * risk_reward_ratio
        return stop_loss, take_profit

    def _submit_entry(
        self,
        side: OrderSide,
        high: float,
        low: float,
        close: float,
    ) -> None:
        assert self.instrument is not None
        if high < low:
            self.log.warning("Bar high is below bar low")
            return

        try:
            quantity = self._position_quantity(close)
            if quantity is None:
                return
            stop_loss, take_profit = self._exit_prices(
                side,
                high,
                low,
                close,
                self.config.stop_buffer_fraction,
                self.config.risk_reward_ratio,
            )
            stop_price = self.instrument.make_price(stop_loss)
            take_profit_price = self.instrument.make_price(take_profit)
        except ValueError:
            self.log.warning("Entry or exit value is invalid for the instrument")
            return

        same_side = (
            side == OrderSide.BUY and self.portfolio.is_net_long(self.config.instrument_id)
        ) or (
            side == OrderSide.SELL and self.portfolio.is_net_short(self.config.instrument_id)
        )
        if same_side:
            self._update_exit_orders(stop_price, take_profit_price)
            return

        # Opposite source entries reverse the net position and replace its exits.
        self.cancel_all_orders(self.config.instrument_id)
        self._stop_order = None
        self._take_profit_order = None
        if side == OrderSide.BUY and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif side == OrderSide.SELL and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=stop_price,
            tp_price=take_profit_price,
        )
        for order in order_list.orders:
            tags = order.tags or []
            if "STOP_LOSS" in tags:
                self._stop_order = order
            elif "TAKE_PROFIT" in tags:
                self._take_profit_order = order

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw:self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-band-strategy-with-early-signal-v5", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-band-strategy-with-early-signal-v5", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                     "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                     "actual_notional":minimums.actual_notional})
        return quantity

    def _update_exit_orders(self, stop_price, take_profit_price) -> None:
        """Apply the latest source exit levels to an existing position."""

        if self._stop_order is not None:
            self.modify_order(self._stop_order, trigger_price=stop_price)
        if self._take_profit_order is not None:
            self.modify_order(self._take_profit_order, price=take_profit_price)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ready_bars.clear()
        self._ema = None
        self._upper_cross_low = None
        self._lower_cross_high = None
        self._stop_order = None
        self._take_profit_order = None
