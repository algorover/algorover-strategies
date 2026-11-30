from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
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


class CryptocurrencyRSICurveTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric inputs in the FMZ Pine source."""

    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 100
    buy_zone: PositiveFloat = 49.0
    sell_zone: PositiveFloat = 50.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.1
    leverage: PositiveFloat = 2.5
    stop_loss_ratio: PositiveFloat = 0.2
    take_profit_ratio: PositiveFloat = 1.0
    warmup_days: PositiveInt = 7
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class _PineSignalState:
    """Reproduce the source WiMA volume RSI and volatility state bar by bar."""

    def __init__(self, period: int, buy_zone: float, sell_zone: float) -> None:
        self.period = period
        self.buy_zone = buy_zone
        self.sell_zone = sell_zone
        self.closes: deque[float] = deque(maxlen=period)
        self.previous_close: float | None = None
        self.up_wima = 0.0
        self.down_wima = 0.0
        self.volatility_up = 0.0
        self.volatility_down = 0.0
        self.position_state = 0
        self.previous_volume_rsi: float | None = None

    def update(self, close: float, volume: float) -> tuple[bool, bool]:
        """Return ``(long_entry, long_exit)`` after consuming one closed bar."""

        if self.previous_close is None:
            self.closes.append(close)
            self.previous_close = close
            return False, False

        difference = close - self.previous_close
        upward_volume = abs(difference) * volume if difference > 0.0 else 0.0
        downward_volume = abs(difference) * volume if difference < 0.0 else 0.0
        self.up_wima = (upward_volume + self.up_wima * (self.period - 1)) / self.period
        self.down_wima = (downward_volume + self.down_wima * (self.period - 1)) / self.period

        denominator = self.up_wima + self.down_wima
        volume_rsi = 100.0 * self.up_wima / denominator if denominator > 0.0 else float("nan")

        self.closes.append(close)
        if len(self.closes) == self.period:
            mean = sum(self.closes) / self.period
            variance = sum((value - mean) ** 2 for value in self.closes) / self.period
            standard_deviation = sqrt(max(variance, 0.0))
            upward_deviation = standard_deviation if difference > 0.0 else 0.0
            downward_deviation = 0.0 if difference > 0.0 else standard_deviation
            self.volatility_up = (13.0 * self.volatility_up + upward_deviation) / 14.0
            self.volatility_down = (13.0 * self.volatility_down + downward_deviation) / 14.0
            volatility_total = self.volatility_up + self.volatility_down
            if volatility_total > 0.0:
                volatility_rsi = 100.0 * self.volatility_up / volatility_total
                if volatility_rsi < self.buy_zone:
                    self.position_state = -1
                elif volatility_rsi > self.sell_zone:
                    self.position_state = 1

        previous = self.previous_volume_rsi
        long_entry = (
            previous is not None
            and isfinite(previous)
            and previous <= self.sell_zone
            and volume_rsi > self.sell_zone
            and self.position_state == 1
        )
        long_exit = (
            previous is not None
            and isfinite(previous)
            and previous >= self.buy_zone
            and volume_rsi < self.buy_zone
            and self.position_state == -1
        )
        self.previous_volume_rsi = volume_rsi
        self.previous_close = close
        return long_entry, long_exit

    def reset(self) -> None:
        self.__init__(self.period, self.buy_zone, self.sell_zone)


class CryptocurrencyRSICurveTracking(Strategy):
    """Trade the long-only FMZ volume-RSI and volatility-state signals."""

    def __init__(self, config: CryptocurrencyRSICurveTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds the exposure envelope")
        if not 0.001 <= config.stop_loss_ratio < 1:
            raise ValueError("stop_loss_ratio must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_state = _PineSignalState(config.period, config.buy_zone, config.sell_zone)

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
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        long_entry, long_exit = self._update_signals(bar)
        if long_exit and self.portfolio.is_net_long(self.config.instrument_id):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not long_entry or self._has_exposure():
            return

        quantity_value = self._entry_quantity(bar.close.as_double())
        if quantity_value is not None:
            self._submit_long_bracket(quantity_value, bar.close.as_double())

    def _update_signals(self, bar: Bar) -> tuple[bool, bool]:
        return self.signal_state.update(bar.close.as_double(), bar.volume.as_double())

    def _has_exposure(self) -> bool:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return True
        if self.portfolio.is_net_short(self.config.instrument_id):
            return True
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return True
        return bool(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _entry_quantity(self, price: float):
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
                strategy_slug="cryptocurrency-rsi-curve-tracking", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cryptocurrency-rsi-curve-tracking", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _exit_prices(self, reference_price: float) -> tuple[float, float]:
        """Return ``(take_profit_price, stop_trigger_price)`` for a long entry."""

        return (
            reference_price * (1.0 + self.config.take_profit_ratio),
            reference_price * (1.0 - self.config.stop_loss_ratio),
        )

    def _submit_long_bracket(self, quantity_value: float, reference_price: float) -> None:
        assert self.instrument is not None
        try:
            take_profit, stop_loss = self._exit_prices(reference_price)
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity_value,
                tp_price=self.instrument.make_price(take_profit),
                tp_post_only=False,
                sl_trigger_price=self.instrument.make_price(stop_loss),
            )
        except ValueError as exc:
            self.log.error(f"Unable to build long bracket: {exc}")
            return

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
