from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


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


class _DailyCpr:
    def __init__(self) -> None:
        self.pivot = 0.0
        self.bc = 0.0
        self.tc = 0.0
        self.width = 0.0
        self.ready = False

    def update(self, high: float, low: float, close: float) -> None:
        pivot = (high + low + close) / 3.0
        bc = (high + low) / 2.0
        tc = pivot + (pivot - bc)
        self.pivot = pivot
        self.bc = bc
        self.tc = tc
        self.width = tc - bc
        self.ready = True


class CprBreakoutMomentumBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ema_length: PositiveInt = 20
    rsi_length: PositiveInt = 14
    volume_ma_length: PositiveInt = 20
    enable_divergence: bool = True
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.62
    warmup_days: PositiveInt = 60


class CprBreakoutMomentumBracket(Strategy):
    """Daily CPR breakout with EMA trend, volume and RSI divergence brackets.

    FMZ index 4303 (Multi-Timeframe-CPR-Breakout-Momentum-Trading-Strategy.md).
    Long when ``close > tc`` in bullish EMA phase with volume filter and optional
    bullish RSI divergence; short below ``bc``. CPR-width stop/limit brackets.
    Daily CPR via ``request.security`` D timeframe. No Pine backtest period;
    chart TF ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-19: refresh CPR brackets each bar the entry condition
    stays true while in position (Pine re-issues ``strategy.exit`` on every
    ``long_condition`` / ``short_condition`` bar).
    """

    def __init__(self, config: CprBreakoutMomentumBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed the measured exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._cpr = _DailyCpr()
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._volume_window: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._prev_rsi: float | None = None
        self._bullish_lows: deque[float] = deque(maxlen=2)
        self._bearish_highs: deque[float] = deque(maxlen=2)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in {self.signal_bar_type, self.daily_bar_type}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._cpr.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._cpr.update(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        long_sig, short_sig = self._advance(bar, trade=True)
        if is_long:
            if long_sig:
                self._arm_brackets(long=True)
            if self._bracket_hit(high=high, low=low, is_long=True):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = False
        elif is_short:
            if short_sig:
                self._arm_brackets(long=False)
            if self._bracket_hit(high=high, low=low, is_long=False):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._arm_brackets(long=True)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._arm_brackets(long=False)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        volume = bar.volume.as_double()
        self._ema.update_raw(close)
        self._rsi.update(close)
        self._volume_window.append(volume)
        prior_rsi = self._prev_rsi
        rsi_val = self._rsi.value
        if prior_rsi is not None and self._rsi.initialized:
            if prior_rsi <= 30.0 < rsi_val:
                self._bullish_lows.append(low)
            if prior_rsi >= 70.0 > rsi_val:
                self._bearish_highs.append(high)
        self._prev_rsi = rsi_val if self._rsi.initialized else prior_rsi
        long_sig = short_sig = False
        if (
            trade
            and self._cpr.ready
            and self._ema.initialized
            and len(self._volume_window) == self._volume_window.maxlen
        ):
            vol_avg = sum(self._volume_window) / len(self._volume_window)
            bullish = close > self._ema.value
            bearish = close < self._ema.value
            bullish_div = (
                len(self._bullish_lows) == 2 and self._bullish_lows[-1] > self._bullish_lows[0]
            )
            bearish_div = (
                len(self._bearish_highs) == 2 and self._bearish_highs[-1] < self._bearish_highs[0]
            )
            div_ok_long = not self.config.enable_divergence or bullish_div
            div_ok_short = not self.config.enable_divergence or bearish_div
            long_sig = (
                close > self._cpr.tc
                and bullish
                and div_ok_long
                and volume > vol_avg
            )
            short_sig = (
                close < self._cpr.bc
                and bearish
                and div_ok_short
                and volume > vol_avg
            )
        return long_sig, short_sig

    def _arm_brackets(self, *, long: bool) -> None:
        width = self._cpr.width
        if long:
            self._stop_price = self._cpr.bc - 0.5 * width
            self._take_profit_price = self._cpr.tc + 1.5 * width
        else:
            self._stop_price = self._cpr.tc + 0.5 * width
            self._take_profit_price = self._cpr.bc - 1.5 * width

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
                strategy_slug="cpr-breakout-momentum-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cpr-breakout-momentum-bracket", instrument_id=str(self.config.instrument_id),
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
        self._prev_rsi = None
        self._volume_window.clear()
        self._bullish_lows.clear()
        self._bearish_highs.clear()
        self._clear_brackets()
