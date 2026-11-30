from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class BbAdxSupertrendMacdAtrFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    adx_di_length: PositiveInt = 17
    adx_length: PositiveInt = 14
    adx_entry_threshold: PositiveFloat = 25.0
    adx_exit_threshold: PositiveFloat = 20.0
    supertrend_length: PositiveInt = 10
    supertrend_multiplier: PositiveFloat = 3.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    atr_length: PositiveInt = 14
    atr_trail_multiplier: PositiveFloat = 1.5
    volume_ma_length: PositiveInt = 20
    volume_spike_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90


class BbAdxSupertrendMacdAtrFlip(Strategy):
    """BB breakout with ADX, volume, SuperTrend filter; MACD/ATR/ADX exits.

    FMZ index 4010 (Multi-Indicator-Trend-Following-Strategy-with-Bollinger-Bands-and-ATR-Dynamic-Stop-Loss.md).
    Long on close crossing above upper BB with ADX>25, volume spike, and close above SuperTrend;
  short mirrored on lower BB. Exit long on MACD bear cross, close below ATR trail from bar high,
    or ADX below exit threshold; short exit mirrored. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Pine trailing stop is recalculated each bar; port uses ratcheting high/low water ATR trail.
    2026-08-18: SuperTrend now matches Pine ta.supertrend (hl2 bands, current-bar line).
    """

    def __init__(self, config: BbAdxSupertrendMacdAtrFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        cap = max(int(config.bb_length), int(config.volume_ma_length)) + 5
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=cap)
        self._volumes: deque[float] = deque(maxlen=cap)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._st_atr = AverageTrueRange(int(config.supertrend_length), ma_type=MovingAverageType.WILDER)
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_close_sig: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._supertrend_upper: float | None = None
        self._supertrend_lower: float | None = None
        self._supertrend_direction: int | None = None
        self._previous_supertrend: float | None = None
        self._trail_stop = 0.0
        self._hwm = 0.0
        self._lwm = 0.0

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
        if signals is None or self._has_pending():
            return
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long:
            self._hwm = max(self._hwm, high)
            trail = self._hwm - float(self.config.atr_trail_multiplier) * float(self._atr.value)
            self._trail_stop = max(self._trail_stop, trail)
            if signals["long_exit"] or low <= self._trail_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._reset_trail()
                is_long = False
        if is_short:
            self._lwm = min(self._lwm if self._lwm > 0 else low, low)
            trail = self._lwm + float(self.config.atr_trail_multiplier) * float(self._atr.value)
            self._trail_stop = min(self._trail_stop, trail) if self._trail_stop > 0 else trail
            if signals["short_exit"] or high >= self._trail_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._reset_trail()
                is_short = False

        if signals["long_entry"] and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._hwm = high
            self._trail_stop = close - float(self.config.atr_trail_multiplier) * float(self._atr.value)
            self._enter(OrderSide.BUY, close)
        elif signals["short_entry"] and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._lwm = low
            self._trail_stop = close + float(self.config.atr_trail_multiplier) * float(self._atr.value)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close_sig = self._prev_close_sig
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal

        self._closes.append(close)
        self._volumes.append(volume)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._st_atr.update_raw(high, low, close)

        bb_len = int(self.config.bb_length)
        vol_len = int(self.config.volume_ma_length)
        if len(self._closes) < bb_len or len(self._volumes) < vol_len:
            return None
        if not all(
            x.initialized
            for x in (self._macd_fast, self._macd_slow, self._atr, self._st_atr)
        ):
            return None

        closes = list(self._closes)
        basis = sum(closes[-bb_len:]) / bb_len
        dev = sqrt(sum((x - basis) ** 2 for x in closes[-bb_len:]) / bb_len)
        upper = basis + float(self.config.bb_multiplier) * dev
        lower = basis - float(self.config.bb_multiplier) * dev
        vol_ma = sum(list(self._volumes)[-vol_len:]) / vol_len
        volume_spike = volume > vol_ma * float(self.config.volume_spike_multiplier)

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._prev_close_sig = close
            self._prev_upper = upper
            self._prev_lower = lower
            return None

        signal_line = float(self._macd_signal.value)
        adx_val = self._update_adx(high, low, close)
        st_line = self._update_supertrend(high, low, close)
        if adx_val is None or st_line is None or prev_close_sig is None:
            self._prev_close_sig = close
            self._prev_upper = upper
            self._prev_lower = lower
            self._prev_macd = macd_line
            self._prev_signal = signal_line
            return None

        long_entry = (
            prev_upper is not None
            and _crossed_over(prev_close_sig, prev_upper, close, upper)
            and adx_val > float(self.config.adx_entry_threshold)
            and volume_spike
            and close > st_line
        )
        short_entry = (
            prev_lower is not None
            and _crossed_under(prev_close_sig, prev_lower, close, lower)
            and adx_val > float(self.config.adx_entry_threshold)
            and volume_spike
            and close < st_line
        )
        long_exit = short_exit = False
        if trade and prev_macd is not None and prev_signal is not None:
            long_exit = (
                _crossed_under(prev_macd, prev_signal, macd_line, signal_line)
                or adx_val < float(self.config.adx_exit_threshold)
            )
            short_exit = (
                _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
                or adx_val < float(self.config.adx_exit_threshold)
            )

        self._prev_close_sig = close
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_exit": long_exit,
            "short_exit": short_exit,
        }

    def _update_adx(self, high: float, low: float, close: float) -> float | None:
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if prev_high is None or prev_low is None or prev_close is None:
            return None
        up = high - prev_high
        down = prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        period = int(self.config.adx_length)
        self._tr_rma = _rma_step(self._tr_rma, tr, period)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, period)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, period)
        if self._tr_rma is None or self._tr_rma == 0.0:
            return None
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        self._adx_rma = _rma_step(self._adx_rma, dx, period)
        return self._adx_rma

    def _update_supertrend(self, high: float, low: float, close: float) -> float | None:
        if not self._st_atr.initialized:
            return None
        atr = float(self._st_atr.value)
        mult = float(self.config.supertrend_multiplier)
        midpoint = (high + low) / 2.0
        basic_upper = midpoint + mult * atr
        basic_lower = midpoint - mult * atr
        previous_upper = self._supertrend_upper
        previous_lower = self._supertrend_lower
        previous_close = self._prev_close
        if previous_upper is None or previous_close is None or previous_close > previous_upper:
            upper = basic_upper
        else:
            upper = min(basic_upper, previous_upper)
        if previous_lower is None or previous_close is None or previous_close < previous_lower:
            lower = basic_lower
        else:
            lower = max(basic_lower, previous_lower)

        if self._supertrend_direction is None or previous_upper is None:
            direction = 1
        elif self._previous_supertrend == previous_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self._supertrend_upper = upper
        self._supertrend_lower = lower
        self._supertrend_direction = direction
        supertrend = lower if direction < 0 else upper
        self._previous_supertrend = supertrend
        return supertrend

    def _reset_trail(self) -> None:
        self._trail_stop = 0.0
        self._hwm = 0.0
        self._lwm = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        if price <= 0.0:
            return None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double() if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-adx-supertrend-macd-atr-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-adx-supertrend-macd-atr-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        self._plus_rma = self._minus_rma = self._tr_rma = self._adx_rma = None
        self._prev_high = self._prev_low = self._prev_close = None
        self._prev_close_sig = self._prev_upper = self._prev_lower = None
        self._prev_macd = self._prev_signal = None
        self._supertrend_upper = self._supertrend_lower = None
        self._supertrend_direction = self._previous_supertrend = None
        self._reset_trail()
