from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _price_value(value: object) -> float:
    as_double = getattr(value, "as_double", None)
    return float(as_double()) if callable(as_double) else float(value)


class DailyOpenEmaTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_type: BarType
    ema_fast: PositiveInt = 38
    ema_slow: PositiveInt = 150
    start_hour: int = 11
    end_hour: int = 16
    trail_activation_pct: PositiveFloat = 0.1
    trail_offset_pct: PositiveFloat = 0.01
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.2
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 90


class DailyOpenEmaTrailFlip(Strategy):
    """Prior-day open/close plus EMA stack entries with percent trailing stop.

    FMZ index 5520 (追踪金本位价值的动态移动平均线策略Daily-Moving-Average-
    Tracking-Strategy-for-Gold-Value.md). Long when prior daily close exceeds open,
    price is above prior daily open, fast EMA exceeds slow EMA, and UTC hour is
    within the session window; short on the mirror. Trailing stop uses percent
    activation/offset replacing Pine pip ticks. Source ``period: 45m`` remapped to
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 45m); EMA 50→38 and 200→150 by 45/60 ratio.
    """

    def __init__(self, config: DailyOpenEmaTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.trail_offset_pct < 100:
            raise ValueError("trail_offset_pct must be at least 0.001 and below 100")
        self._held_bars = 0
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = config.daily_bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._prev_daily_open: float | None = None
        self._prev_daily_close: float | None = None
        self._trail_stop = 0.0
        self._trail_armed = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.daily_bar_type, start=start)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.daily_bar_type)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.daily_bar_type:
                self._prev_daily_open = data.open.as_double()
                self._prev_daily_close = data.close.as_double()
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._prev_daily_open = bar.open.as_double()
            self._prev_daily_close = bar.close.as_double()
            return
        if bar.bar_type != self.signal_bar_type:
            return
        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        long_cond, short_cond = state or (False, False)
        if is_long or is_short:
            self._held_bars += 1
            self._update_trail(close, high, low, is_long)
            stop_hit = self._trail_stop > 0.0 and (
                (is_long and low <= self._trail_stop) or (is_short and high >= self._trail_stop)
            )
            opposite = ((is_long and short_cond and self.config.allow_short)
                        or (is_short and long_cond and self.config.allow_long))
            if self._exit_pending or stop_hit or opposite or self._held_bars >= self.config.max_hold_bars:
                self._exit_pending = True
                self.cancel_all_orders(trade_id)
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._held_bars = 0
        self._exit_pending = False
        self._clear_trail()
        if long_cond and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
        elif short_cond and self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        if (
            not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or self._prev_daily_open is None
            or self._prev_daily_close is None
        ):
            return None
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        hour = bar_time.hour
        time_allowed = int(self.config.start_hour) <= hour <= int(self.config.end_hour)
        fast = float(self._ema_fast.value)
        slow = float(self._ema_slow.value)
        daily_open = self._prev_daily_open
        daily_close = self._prev_daily_close
        long_cond = (
            daily_close > daily_open
            and close > daily_open
            and fast > slow
            and time_allowed
        )
        short_cond = (
            daily_close < daily_open
            and close < daily_open
            and fast < slow
            and time_allowed
        )
        if not trade:
            return None
        return long_cond, short_cond

    def _update_trail(self, close: float, high: float, low: float, is_long: bool) -> None:
        activation = float(self.config.trail_activation_pct) / 100.0
        offset = float(self.config.trail_offset_pct) / 100.0
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        entry = _price_value(positions[0].avg_px_open) if positions else close
        if is_long:
            if not self._trail_armed and high >= entry * (1.0 + activation):
                self._trail_armed = True
                self._trail_stop = high * (1.0 - offset)
            elif self._trail_armed:
                self._trail_stop = max(self._trail_stop, high * (1.0 - offset))
        else:
            if not self._trail_armed and low <= entry * (1.0 - activation):
                self._trail_armed = True
                self._trail_stop = low * (1.0 + offset)
            elif self._trail_armed:
                self._trail_stop = min(self._trail_stop, low * (1.0 + offset)) if self._trail_stop > 0.0 else low * (1.0 + offset)

    def _clear_trail(self) -> None:
        self._trail_stop = 0.0
        self._trail_armed = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
                strategy_slug="daily-open-ema-trail-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-open-ema-trail-flip", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._exit_pending = False
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._prev_daily_open = None
        self._prev_daily_close = None
        self._clear_trail()
