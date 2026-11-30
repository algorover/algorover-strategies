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


class PineEma:
    """Track a Pine-compatible EMA seeded by the first available value."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class WilderAtr:
    """Track Pine ATR using an SMA seed followed by Wilder smoothing."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + true_range) / self.length
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self._previous_close = None
        self.value = None


class DailyAtrFilter:
    """Aggregate hourly bars and expose confirmed daily ATR percentage data."""

    _DAY_NS = 86_400_000_000_000

    def __init__(self, atr_length: int, ma_length: int, ma_type: str) -> None:
        self._atr = WilderAtr(atr_length)
        self._ema = PineEma(ma_length)
        self._sma_values: deque[float] = deque(maxlen=ma_length)
        self._ma_type = ma_type
        self._day: int | None = None
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self.atr_value: float | None = None
        self.ma_value: float | None = None

    def update(self, timestamp_ns: int, high: float, low: float, close: float) -> None:
        """Consume one bar and finalize the prior UTC day on a day transition."""

        day = (timestamp_ns - 1) // self._DAY_NS
        if self._day is None:
            self._start(day, high, low, close)
            return
        if day == self._day:
            self._high = max(self._high, high)
            self._low = min(self._low, low)
            self._close = close
            return
        self._finish()
        self._start(day, high, low, close)

    def _start(self, day: int, high: float, low: float, close: float) -> None:
        self._day = day
        self._high = high
        self._low = low
        self._close = close

    def _finish(self) -> None:
        self.atr_value = self._atr.update(self._high, self._low, self._close)
        if self.atr_value is None or self._close == 0.0:
            return
        atr_percent = self.atr_value / self._close * 100.0
        if self._ma_type == "EMA":
            self.ma_value = self._ema.update(atr_percent)
        else:
            self._sma_values.append(atr_percent)
            if len(self._sma_values) == self._sma_values.maxlen:
                self.ma_value = sum(self._sma_values) / len(self._sma_values)

    def reset(self) -> None:
        self._atr.reset()
        self._ema.reset()
        self._sma_values.clear()
        self._day = None
        self.atr_value = None
        self.ma_value = None


class DemaEmaAtrVolatilityShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 438032 migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    dema_length: PositiveInt = 10
    ema_length: PositiveInt = 25
    ema_offset: int = 0
    atr_lookback: PositiveInt = 14
    atr_ma_length: PositiveInt = 20
    atr_ma_type: str = "EMA"
    stop_loss_atr_or_percent: PositiveFloat = 5.0
    stop_multiplier: PositiveFloat = 1.0
    minimum_profit_percent: PositiveFloat = 20.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.1
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 40


class DemaEmaAtrVolatilityShort(Strategy):
    """Enter short on a DEMA crossunder when confirmed daily ATR% is elevated.

    The Pine exit order is guarded by ``strategy.position_size > 0`` even
    though this strategy only opens negative-sized short positions. Therefore
    the source never activates its crossover limit or saved stop order. This
    implementation retains the entry signal and adds a 168-hour-bar holding
    limit; source stop/target parameters remain inactive.
    """

    def __init__(self, config: DemaEmaAtrVolatilityShortConfig) -> None:
        super().__init__(config)
        if config.atr_ma_type not in {"EMA", "SMA"}:
            raise ValueError("atr_ma_type must be EMA or SMA")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self._dema_first = PineEma(int(config.dema_length))
        self._dema_second = PineEma(int(config.dema_length))
        self._ema = PineEma(int(config.ema_length))
        self._hourly_atr = WilderAtr(14)
        self._daily_filter = DailyAtrFilter(
            int(config.atr_lookback),
            int(config.atr_ma_length),
            config.atr_ma_type,
        )
        self._previous_dema: float | None = None
        self._previous_ema: float | None = None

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
            self._update(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._update(bar, trade=True)

    def _update(self, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._daily_filter.update(bar.ts_event, high, low, close)
        hourly_atr = self._hourly_atr.update(high, low, close)
        first = self._dema_first.update(close)
        dema = 2.0 * first - self._dema_second.update(first)
        ema = self._ema.update(close)
        crossed_under = (
            self._previous_dema is not None
            and self._previous_ema is not None
            and self._previous_dema >= self._previous_ema
            and dema < ema
        )
        self._previous_dema = dema
        self._previous_ema = ema
        if trade and self._holding_limit_reached():
            return
        daily_atr = self._daily_filter.atr_value
        daily_ma = self._daily_filter.ma_value
        if not trade or not crossed_under or hourly_atr is None or daily_atr is None or daily_ma is None:
            return
        atr_percent = daily_atr / close * 100.0 if close else 0.0
        has_position = self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        )
        if atr_percent <= daily_ma or has_position or self._has_pending():
            return
        self._enter_short(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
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
                strategy_slug="dema-ema-atr-volatility-short", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-ema-atr-volatility-short", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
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

    def _enter_short(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._dema_first.reset()
        self._dema_second.reset()
        self._ema.reset()
        self._hourly_atr.reset()
        self._daily_filter.reset()
        self._previous_dema = None
        self._previous_ema = None
