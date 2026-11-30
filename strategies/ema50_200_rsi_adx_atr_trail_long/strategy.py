from __future__ import annotations

from datetime import timedelta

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


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _PineAdx:
    def __init__(self, length: int) -> None:
        self._length = length
        self._plus_dm = _WilderRma(length)
        self._minus_dm = _WilderRma(length)
        self._tr = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        plus_dm = max(high - self._prev_high, 0.0)
        minus_dm = max(self._prev_low - low, 0.0)
        prev_close = self._prev_close
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        plus_r = self._plus_dm.update(plus_dm)
        minus_r = self._minus_dm.update(minus_dm)
        tr_r = self._tr.update(tr)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if plus_r is None or minus_r is None or tr_r is None or tr_r == 0.0:
            return
        plus_di = 100.0 * plus_r / tr_r
        minus_di = 100.0 * minus_r / tr_r
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


STRATEGY_SLUG = "ema50-200-rsi-adx-atr-trail-long"


class Ema50200RsiAdxAtrTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_ema_length: PositiveInt = 200
    short_ema_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_buy_level: PositiveFloat = 50.0
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    trend_bars_min: PositiveInt = 10
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.5
    trail_atr_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema50200RsiAdxAtrTrailLong(Strategy):
    """EMA50/200 trend long with RSI, ADX filter and ATR trailing stop.

    FMZ index 4221 (多重均线趋势追踪与风控优化量化交易策略-Multi-Moving-Average-Trend-Following-and-Risk-Management-Quantitative-Trading-Strategy.md).
    Long when short EMA above long EMA for more than 10 bars, RSI above 50, ADX above 20.
    Pine ``strategy.exit`` trailing stop uses ``trail_points`` and ``trail_offset`` at 1.5×ATR.
    Position sizing uses managed ``order_fraction`` instead of Pine risk-percent qty.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The initial ATR stop (entry-bar low minus
    ``atr_multiplier`` x ATR) and trailing state are recorded only when the opening order is
    submitted. A stop breach, or a long position without a recorded stop, cancels open
    orders and closes reduce-only through a persistent latch until flat with no pending
    orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, unprotected-position exit and
    exit latch.
    """

    def __init__(self, config: Ema50200RsiAdxAtrTrailLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_long = ExponentialMovingAverage(int(config.long_ema_length))
        self._ema_short = ExponentialMovingAverage(int(config.short_ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._adx = _PineAdx(int(config.adx_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._bars_since_short_below_long = 0
        self._trail_stop_price = 0.0
        self._entry_price = 0.0
        self._trail_active = False
        self._peak_since_entry = 0.0
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        low = bar.low.as_double()
        high = bar.high.as_double()
        long_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        if self._exit_pending or (
            in_position and (self._trail_stop_price <= 0.0 or low <= self._trail_stop_price)
        ):
            # Stop breach, or a position without a recorded stop (unprotected).
            self._reset_trail()
            if self._latch_exit(in_position):
                return
            is_long = False
        if long_sig is None:
            return
        if is_long:
            self._update_trail(high)
        if long_sig and not is_long and not self._has_pending():
            self._open(bar.close.as_double(), high=high, low=low)

    def _open(self, close: float, *, high: float, low: float) -> None:
        if not self._enter(OrderSide.BUY, close):
            return
        self._entry_price = close
        self._peak_since_entry = high
        self._trail_active = False
        atr_val = self._atr.value
        if atr_val is not None:
            self._trail_stop_price = low - float(self.config.atr_multiplier) * atr_val
        else:
            self._trail_stop_price = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _update_trail(self, high: float) -> None:
        atr_val = self._atr.value
        if atr_val is None or self._entry_price <= 0.0:
            return
        trail_pts = float(self.config.trail_atr_mult) * atr_val
        trail_off = float(self.config.trail_atr_mult) * atr_val
        self._peak_since_entry = max(self._peak_since_entry, high)
        if not self._trail_active and self._peak_since_entry >= self._entry_price + trail_pts:
            self._trail_active = True
        if self._trail_active:
            candidate = self._peak_since_entry - trail_off
            self._trail_stop_price = max(self._trail_stop_price, candidate)

    def _reset_trail(self) -> None:
        self._trail_stop_price = 0.0
        self._entry_price = 0.0
        self._trail_active = False
        self._peak_since_entry = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_long.update_raw(close)
        self._ema_short.update_raw(close)
        self._rsi.update(close)
        self._adx.update(high, low, close)
        self._atr.update(high, low, close)
        if not (
            self._ema_long.initialized
            and self._ema_short.initialized
            and self._rsi.initialized
            and self._adx.initialized
            and self._atr.value is not None
        ):
            return None
        short_val = float(self._ema_short.value)
        long_val = float(self._ema_long.value)
        if short_val <= long_val:
            self._bars_since_short_below_long = 0
        else:
            self._bars_since_short_below_long += 1
        trend_confirmed = self._bars_since_short_below_long > int(self.config.trend_bars_min)
        long_sig = (
            short_val > long_val
            and self._rsi.value > float(self.config.rsi_buy_level)
            and self._adx.adx > float(self.config.adx_threshold)
            and trend_confirmed
        )
        if not trade:
            return None
        return long_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._ema_long.reset()
        self._ema_short.reset()
        self._bars_since_short_below_long = 0
        self._reset_trail()
