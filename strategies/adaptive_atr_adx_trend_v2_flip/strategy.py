from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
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

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _hull(values: deque[float], length: int) -> float | None:
    if length < 1 or len(values) < length + isqrt(length):
        return None
    seq = list(values)

    def wma(window: list[float]) -> float:
        denom = len(window) * (len(window) + 1) / 2.0
        return sum((i + 1) * v for i, v in enumerate(window)) / denom

    half = max(1, length // 2)
    root = max(1, isqrt(length))
    transformed: list[float] = []
    for end in range(len(seq) - root + 1, len(seq) + 1):
        long_w = wma(seq[end - length : end])
        short_w = wma(seq[end - half : end])
        transformed.append(2.0 * short_w - long_w)
    return wma(transformed)


class AdaptiveAtrAdxTrendV2FlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 21
    atr_mult_rising: PositiveFloat = 3.5
    atr_mult_falling: PositiveFloat = 1.75
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 30.0
    adx_above_uses_falling_mult: bool = True
    use_heiken_ashi: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 40
    warmup_days: PositiveInt = 90


class AdaptiveAtrAdxTrendV2Flip(Strategy):
    """Adaptive ATR-ADX band trend flip on trend change.

    FMZ index 5211 (An-Adaptive-ATR-ADX-Trend-Strategy-V2.md). Wilder-style DI/ADX
    selects ATR multiplier; ratcheting TUp/TDown bands set sticky trend; long/short
    on ``change(trend)``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Heikin-Ashi optional (default off). Managed ``order_fraction`` replaces Pine qty.
    """

    def __init__(self, config: AdaptiveAtrAdxTrendV2FlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._plus_dm_rma = _WilderRma(int(config.adx_length))
        self._minus_dm_rma = _WilderRma(int(config.adx_length))
        self._tr_rma = _WilderRma(int(config.adx_length))
        self._dx_window: deque[float] = deque(maxlen=int(config.adx_length))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_src: float | None = None
        self._prev_bar_close: float | None = None
        self._ha_open: float | None = None
        self._adx = 0.0
        self._prev_adx: float | None = None
        self._dip = 0.0
        self._din = 0.0
        self._m = float(config.atr_mult_rising)
        self._t_up = 0.0
        self._t_down = 0.0
        self._trend = 1
        self._prev_trend = 1
        self._ready = False
        self._entry_price = 0.0
        self._hold_bars = 0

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
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return
        if not long_sig and not short_sig:
            return
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        ohlc4 = (open_ + high + low + close) / 4.0

        if self.config.use_heiken_ashi:
            ha_close = ohlc4
            ha_open = (
                (self._ha_open + self._prev_bar_close) / 2.0
                if self._ha_open is not None and self._prev_bar_close is not None
                else (open_ + close) / 2.0
            )
            ha_high = max(high, ha_open, ha_close)
            ha_low = min(low, ha_open, ha_close)
            src = ha_close
            c = ha_close
            t = (ha_high + ha_low) / 2.0
            tr = max(
                abs(ha_high - (self._prev_bar_close or ha_close)),
                abs(ha_low - (self._prev_bar_close or ha_close)),
                ha_high - ha_low,
            )
            self._ha_open = ha_open
        else:
            src = (high + low + close) / 3.0
            c = close
            t = (high + low) / 2.0
            tr = max(
                high - low,
                abs(high - (self._prev_close or close)),
                abs(low - (self._prev_close or close)),
            )
            self._atr.update_raw(high, low, close)

        if self.config.use_heiken_ashi:
            self._atr.update_raw(ha_high, ha_low, ha_close)

        if self._prev_high is not None and self._prev_low is not None:
            up_move = high - self._prev_high
            down_move = self._prev_low - low
            plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
            minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
            tr_r = self._tr_rma.update(tr)
            plus_r = self._plus_dm_rma.update(plus_dm)
            minus_r = self._minus_dm_rma.update(minus_dm)
            if tr_r is not None and plus_r is not None and minus_r is not None and tr_r > 0.0:
                self._dip = 100.0 * plus_r / tr_r
                self._din = 100.0 * minus_r / tr_r
                denom = max(self._dip + self._din, 1e-9)
                dx = 100.0 * abs(self._dip - self._din) / denom
                self._dx_window.append(dx)
                if len(self._dx_window) == int(self.config.adx_length):
                    self._prev_adx = self._adx
                    self._adx = sum(self._dx_window) / len(self._dx_window)

        long_sig = short_sig = False
        if self._atr.initialized and len(self._dx_window) == int(self.config.adx_length):
            atr_val = float(self._atr.value)
            adx_rising = self._prev_adx is not None and self._adx > self._prev_adx
            adx_falling = self._prev_adx is not None and self._adx < self._prev_adx
            thresh = float(self.config.adx_threshold)
            m1 = float(self.config.atr_mult_rising)
            m2 = float(self.config.atr_mult_falling)
            above = bool(self.config.adx_above_uses_falling_mult)
            if adx_rising and (self._adx < thresh or not above):
                self._m = m1
            elif adx_falling or (self._adx > thresh and above):
                self._m = m2
            m_up = self._m if self._dip >= self._din else m2
            m_dn = self._m if self._din >= self._dip else m2
            up = t - m_up * atr_val
            dn = t + m_dn * atr_val
            prev_src = self._prev_src if self._prev_src is not None else src
            prev_c = self._prev_bar_close if self._prev_bar_close is not None else c
            prev_t_up = self._t_up
            prev_t_down = self._t_down
            if self._ready:
                if max(prev_src, prev_c) > prev_t_up:
                    self._t_up = max(up, prev_t_up)
                else:
                    self._t_up = up
                if min(prev_src, prev_c) < prev_t_down:
                    self._t_down = min(dn, prev_t_down)
                else:
                    self._t_down = dn
            else:
                self._t_up = up
                self._t_down = dn
                self._ready = True

            self._prev_trend = self._trend
            if min(src, min(c, close)) > prev_t_down:
                self._trend = 1
            elif max(src, max(c, close)) < prev_t_up:
                self._trend = -1
            if trade and self._ready:
                change = self._trend - self._prev_trend
                long_sig = change > 0
                short_sig = change < 0

        self._prev_src = src
        self._prev_bar_close = close
        self._prev_close = close
        self._prev_high = high
        self._prev_low = low
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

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
            self._mark_entry(price)

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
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
            emit_order_sizing_rejection(strategy_slug="adaptive-atr-adx-trend-v2-flip", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-atr-adx-trend-v2-flip", instrument_id=str(self.config.instrument_id),
            context={"initial_capital": decision.initial_capital, "leverage": decision.leverage,
                     "order_fraction": decision.order_fraction, "target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._plus_dm_rma.reset()
        self._minus_dm_rma.reset()
        self._tr_rma.reset()
        self._dx_window.clear()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_src = None
        self._prev_bar_close = None
        self._ha_open = None
        self._adx = 0.0
        self._prev_adx = None
        self._m = float(self.config.atr_mult_rising)
        self._t_up = 0.0
        self._t_down = 0.0
        self._trend = 1
        self._prev_trend = 1
        self._ready = False
        self._clear_risk_state()
