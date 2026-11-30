from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _PineSupertrend:
    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close

        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return self.supertrend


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


class _DmiAdx:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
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
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus_di + minus_di
        dx = abs(plus_di - minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class AdaptiveSupertrendAdxRangeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    supertrend_multiplier: PositiveFloat = 2.0
    ema20_period: PositiveInt = 20
    ema50_period: PositiveInt = 50
    adx_threshold: PositiveInt = 25
    adx_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveInt = 70
    rsi_oversold: PositiveInt = 30
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    order_fraction: PositiveFloat
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = None
    warmup_days: PositiveInt = 90


class AdaptiveSupertrendAdxRangeFlip(Strategy):
    """ADX-regime switch between Supertrend trend mode and BB range mode.

    FMZ index 3996 (Adaptive-Multi-Indicator-Strategy-Combining-Trend-Following-and-Range-Trading.md).
    When ADX>25: Supertrend bullish + EMA20>EMA50 + price>VWAP long; bearish mirror short.
    When ADX<=25: BB boundary + RSI extreme entries. Percent stop at entry; exit on
    Supertrend flip or RSI extreme. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-18 review: session VWAP reset per UTC day (Pine ``ta.vwap``), not cumulative.
    """

    def __init__(self, config: AdaptiveSupertrendAdxRangeFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.supertrend_multiplier))
        self._ema20 = ExponentialMovingAverage(int(config.ema20_period))
        self._ema50 = ExponentialMovingAverage(int(config.ema50_period))
        self._dmi = _DmiAdx(int(config.adx_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        bb_len = int(config.bb_length)
        self._bb_closes: deque[float] = deque(maxlen=bb_len)
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._session_day: int | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._side: int = 0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig, exit_long, exit_short = signals
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long and self._stop_price > 0.0 and low <= self._stop_price:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            self._side = 0
            is_long = False
        elif is_short and self._stop_price > 0.0 and high >= self._stop_price:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            self._side = 0
            is_short = False

        if is_long and exit_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            self._side = 0
            is_long = False
        elif is_short and exit_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            self._side = 0
            is_short = False

        if long_sig or short_sig:
            if long_sig:
                if is_short:
                    self.close_all_positions(trade_id, reduce_only=True)
                    is_short = False
                if not is_long:
                    if self._has_pending():
                        return
                    self._enter(OrderSide.BUY, close)
                    is_long = True
                    self._entry_price = close
                    self._stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
                    self._side = 1
            elif short_sig:
                if is_long:
                    self.close_all_positions(trade_id, reduce_only=True)
                    is_long = False
                if not is_short:
                    if self._has_pending():
                        return
                    self._enter(OrderSide.SELL, close)
                    is_short = True
                    self._entry_price = close
                    self._stop_price = close * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                    self._side = -1

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        day_key = dt.year * 10000 + dt.month * 100 + dt.day
        if self._session_day != day_key:
            self._session_day = day_key
            self._cum_pv = 0.0
            self._cum_vol = 0.0
        self._cum_pv += hlc3 * volume
        self._cum_vol += volume
        vwap = self._cum_pv / self._cum_vol if self._cum_vol > 0.0 else close

        self._supertrend.update(high, low, close)
        self._ema20.update_raw(close)
        self._ema50.update_raw(close)
        self._dmi.update(high, low, close)
        self._rsi.update_raw(close)
        self._bb_closes.append(close)

        upper_bb = lower_bb = None
        if len(self._bb_closes) >= int(self.config.bb_length):
            window = list(self._bb_closes)
            basis = sum(window) / len(window)
            variance = sum((x - basis) ** 2 for x in window) / len(window)
            dev = float(self.config.bb_std_dev) * sqrt(variance)
            upper_bb = basis + dev
            lower_bb = basis - dev

        long_sig = short_sig = exit_long = exit_short = False
        if (
            trade
            and self._supertrend.direction is not None
            and self._ema20.initialized
            and self._ema50.initialized
            and self._dmi.initialized
            and self._rsi.initialized
            and upper_bb is not None
            and lower_bb is not None
        ):
            trending = self._dmi.adx > float(self.config.adx_threshold)
            ema_bullish = float(self._ema20.value) > float(self._ema50.value)
            direction = self._supertrend.direction
            rsi_val = float(self._rsi.value)
            if trending:
                long_sig = direction < 0 and ema_bullish and close > vwap
                short_sig = direction > 0 and not ema_bullish and close < vwap
            else:
                long_sig = close <= lower_bb and rsi_val < float(self.config.rsi_oversold)
                short_sig = close >= upper_bb and rsi_val > float(self.config.rsi_overbought)
            exit_long = direction > 0 or rsi_val >= float(self.config.rsi_overbought)
            exit_short = direction < 0 or rsi_val <= float(self.config.rsi_oversold)

        if (
            self._supertrend.direction is None
            or not self._ema20.initialized
            or not self._dmi.initialized
            or not self._rsi.initialized
        ):
            return None
        return long_sig, short_sig, exit_long, exit_short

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
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-supertrend-adx-range-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-supertrend-adx-range-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._supertrend = _PineSupertrend(int(self.config.atr_period), float(self.config.supertrend_multiplier))
        self._ema20.reset()
        self._ema50.reset()
        self._dmi = _DmiAdx(int(self.config.adx_length))
        self._rsi.reset()
        self._bb_closes.clear()
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._session_day = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._side = 0
