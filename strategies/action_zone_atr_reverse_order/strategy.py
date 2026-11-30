from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


class ActionZoneAtrReverseOrderConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 12
    slow_ma_period: PositiveInt = 26
    atr_period: PositiveInt = 14
    atr_inner_multiplier: PositiveFloat = 1.0
    atr_mid_multiplier: PositiveFloat = 2.0
    atr_outer_multiplier: PositiveFloat = 3.0
    min_hold_bars: PositiveInt = 8
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 2


class ActionZoneAtrReverseOrder(Strategy):
    """EMA action-zone reversal strategy with a ratcheting ATR stop.

    The inner and outer ATR multipliers are retained because they are source
    inputs, although the Pine strategy uses them only for chart rendering.
    Execution uses the mid multiplier and the source's hard-coded 2x bands.
    """

    def __init__(self, config: ActionZoneAtrReverseOrderConfig) -> None:
        super().__init__(config)
        if config.fast_ma_period < 2 or config.slow_ma_period < 2 or config.atr_period < 2:
            raise ValueError("Indicator periods must be at least 2")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ma_period))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ma_period))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._previous_bullish: bool | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._hold_length = 0
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._reverse_to_long = False
        self._reverse_to_short = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        signal = self._advance_indicators(bar)
        if signal is None or self._has_pending_orders():
            return

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if not is_long and not is_short:
            self._hold_length = 0
            if signal["go_long"] or self._reverse_to_long:
                self._enter(OrderSide.BUY, bar.close.as_double())
                self._long_stop = signal["fast_ema"] - 2.0 * signal["atr"]
                self._reverse_to_long = False
            elif signal["go_short"] or self._reverse_to_short:
                self._enter(OrderSide.SELL, bar.close.as_double())
                self._short_stop = signal["fast_ema"] + 2.0 * signal["atr"]
                self._reverse_to_short = False
            return

        self._hold_length += 1
        if self._hold_length >= int(self.config.max_hold_bars):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._hold_length = 0
            self._long_stop = None
            self._short_stop = None
            self._reverse_to_long = False
            self._reverse_to_short = False
            return
        if is_long:
            self._manage_long(bar, signal)
        elif is_short:
            self._manage_short(bar, signal)

    def _advance_indicators(self, bar: Bar) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._atr.update_raw(high, low, close)

        ready = self._fast_ema.initialized and self._slow_ema.initialized and self._atr.initialized
        if not ready:
            self._previous_high = high
            self._previous_low = low
            return None

        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        atr = float(self._atr.value)
        bullish = fast > slow
        go_long = self._previous_bullish is False and bullish
        go_short = self._previous_bullish is True and not bullish
        previous_high = self._previous_high
        previous_low = self._previous_low
        over_band = previous_high is not None and previous_high > fast + 2.0 * atr
        under_band = previous_low is not None and previous_low < fast - 2.0 * atr
        self._previous_bullish = bullish
        self._previous_high = high
        self._previous_low = low
        return {
            "go_long": go_long,
            "go_short": go_short,
            "over_band": over_band,
            "under_band": under_band,
            "fast_ema": fast,
            "atr": atr,
            "previous_high": previous_high if previous_high is not None else high,
            "previous_low": previous_low if previous_low is not None else low,
        }

    def _manage_long(self, bar: Bar, signal: dict[str, float | bool]) -> None:
        if self._hold_length > int(self.config.min_hold_bars):
            self._reverse_to_short = True
            if bool(signal["over_band"]):
                self._long_stop = float(signal["previous_low"])
                self._reverse_to_short = False
            if bool(signal["go_short"]):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        candidate = float(signal["fast_ema"]) - float(signal["atr"]) * float(
            self.config.atr_mid_multiplier,
        )
        self._long_stop = candidate if self._long_stop is None else max(self._long_stop, candidate)
        if bar.low.as_double() <= self._long_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _manage_short(self, bar: Bar, signal: dict[str, float | bool]) -> None:
        if self._hold_length > int(self.config.min_hold_bars):
            self._reverse_to_long = True
            if bool(signal["under_band"]):
                self._short_stop = float(signal["previous_high"])
                self._reverse_to_long = False
            if bool(signal["go_long"]):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        candidate = float(signal["fast_ema"]) + float(signal["atr"]) * float(
            self.config.atr_mid_multiplier,
        )
        self._short_stop = candidate if self._short_stop is None else min(self._short_stop, candidate)
        if bar.high.as_double() >= self._short_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="action-zone-atr-reverse-order", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="action-zone-atr-reverse-order", instrument_id=str(self.config.instrument_id),
            context={"initial_capital": decision.initial_capital, "leverage": decision.leverage,
                     "order_fraction": decision.order_fraction, "target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
