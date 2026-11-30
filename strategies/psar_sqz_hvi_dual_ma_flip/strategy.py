from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "psar-sqz-hvi-dual-ma-flip"


def _true_range(high: float, low: float, prev_close: float | None) -> float:
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


def _linear_regression_last(values: list[float]) -> float:
    count = len(values)
    mean_x = (count - 1) / 2.0
    offset = values[0]
    deviations = [value - offset for value in values]
    mean_deviation = sum(deviations) / count
    covariance = sum(
        (index - mean_x) * (deviation - mean_deviation)
        for index, deviation in enumerate(deviations)
    )
    variance = sum((index - mean_x) ** 2 for index in range(count))
    slope = covariance / variance if variance else 0.0
    fitted_deviation = mean_deviation + slope * ((count - 1) - mean_x)
    return offset + fitted_deviation


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._highs.append(high)
            self._lows.append(low)
            self._closes.append(close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        return sar

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


class PsarSqzHviDualMaFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.005
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 1.5
    use_true_range: bool = True
    ema_slow_length: PositiveInt = 200
    sma_fast_length: PositiveInt = 50
    hvi_length: PositiveInt = 200
    hvi_divisor: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 100.0
    stop_loss_pct: PositiveFloat = 999.0
    fill_stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class PsarSqzHviDualMaFlip(Strategy):
    """PSAR, squeeze momentum, HawkEye volume, and dual MA confluence flip.

    FMZ index 5406 (趋势跟踪四元素策略Trend-Tracking-Four-Elements-Strategy.md).
    Long when ``high < PSAR``, price above EMA200/SMA50 with SMA50>EMA200, squeeze
    momentum val>0, and HawkEye green volume; short mirrors. Source ``period: 3m`` →
    ``3-MINUTE-LAST-EXTERNAL``; adaptive PSAR max 0.005 on 3m chart. Squeeze
    momentum keeps a rolling ``close - avg(hl2, sma)`` series for linreg.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A signal against an
    open position closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending; the source bracket is set only when an entry is
    submitted and is rebuilt from the actual average entry after a restart. The
    source bracket (100% / 999%) is effectively inert, so ``fill_stop_loss_pct``
    closes when a completed bar breaches that distance from the actual average entry;
    a net position without a strategy position record is closed. Risk exits latch
    until flat with nothing pending.
    """

    def __init__(self, config: PsarSqzHviDualMaFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_pct < 0.1:
            raise ValueError("stop_loss_pct must be at least 0.1")
        if not 0.1 <= config.fill_stop_loss_pct < 100:
            raise ValueError("fill_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast_length))
        bb_len = int(config.bb_length)
        kc_len = int(config.kc_length)
        hvi_len = int(config.hvi_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._kc_closes: deque[float] = deque(maxlen=kc_len)
        self._highs: deque[float] = deque(maxlen=max(kc_len, hvi_len) + 2)
        self._lows: deque[float] = deque(maxlen=max(kc_len, hvi_len) + 2)
        self._volumes: deque[float] = deque(maxlen=hvi_len + 2)
        self._ranges: deque[float] = deque(maxlen=hvi_len)
        self._sqz_linreg_inputs: deque[float] = deque(maxlen=kc_len)
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["long"] and not is_long:
            if is_short:
                self._clear_brackets()
                self._flip(OrderSide.BUY, close)
            else:
                self._open_deferred(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            if is_long:
                self._clear_brackets()
                self._flip(OrderSide.SELL, close)
            else:
                self._open_deferred(OrderSide.SELL, close)

    def _squeeze_momentum(self) -> float | None:
        kc_len = int(self.config.kc_length)
        if len(self._sqz_linreg_inputs) < kc_len:
            return None
        return _linear_regression_last(list(self._sqz_linreg_inputs))

    def _hvi_flags(self, high: float, low: float, close: float, volume: float) -> tuple[bool, bool]:
        hvi_len = int(self.config.hvi_length)
        if len(self._ranges) < hvi_len or len(self._volumes) < hvi_len + 1:
            return False, False
        range_avg = sum(list(self._ranges)[-hvi_len:]) / hvi_len
        volume_avg = sum(list(self._volumes)[-hvi_len:]) / hvi_len
        high1 = list(self._highs)[-2]
        low1 = list(self._lows)[-2]
        mid1 = (high1 + low1) / 2.0
        divisor = float(self.config.hvi_divisor)
        u1 = mid1 + (high1 - low1) / divisor
        d1 = mid1 - (high1 - low1) / divisor
        range_1 = high - low
        prev_volume = list(self._volumes)[-2]
        r_enabled1 = range_1 > range_avg and close < d1 and volume > volume_avg
        r_enabled2 = close < mid1
        r_enabled = r_enabled1 or r_enabled2
        g_enabled1 = close > mid1
        g_enabled2 = range_1 > range_avg and close > u1 and volume > volume_avg
        g_enabled3 = high > high1 and range_1 < range_avg / 1.5 and volume < volume_avg
        g_enabled4 = low < low1 and range_1 < range_avg / 1.5 and volume > volume_avg
        g_enabled = g_enabled1 or g_enabled2 or g_enabled3 or g_enabled4
        return g_enabled, r_enabled

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        tr = _true_range(high, low, self._prev_close)
        self._prev_close = close
        self._closes.append(close)
        self._kc_closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._ranges.append(tr)
        kc_len = int(self.config.kc_length)
        if len(self._kc_closes) >= kc_len and len(self._highs) >= kc_len:
            kc_highs = list(self._highs)[-kc_len:]
            kc_lows = list(self._lows)[-kc_len:]
            mid = (max(kc_highs) + min(kc_lows)) / 2.0
            ma = sum(list(self._kc_closes)[-kc_len:]) / kc_len
            self._sqz_linreg_inputs.append(close - (mid + ma) / 2.0)
        sar = self._sar.update(high, low, close)
        self._ema_slow.update_raw(close)
        self._sma_fast.update_raw(close)
        if (
            sar is None
            or not self._ema_slow.initialized
            or not self._sma_fast.initialized
        ):
            return None
        momentum = self._squeeze_momentum()
        if momentum is None:
            return None
        g_enabled, r_enabled = self._hvi_flags(high, low, close, volume)
        ema_slow = float(self._ema_slow.value)
        sma_fast = float(self._sma_fast.value)
        psar_long = high < sar
        psar_short = low > sar
        ma_long = close > ema_slow and close > sma_fast and sma_fast > ema_slow
        ma_short = close < ema_slow and close < sma_fast and sma_fast < ema_slow
        if not trade:
            return None
        return {
            "long": psar_long and ma_long and g_enabled and momentum > 0.0,
            "short": psar_short and ma_short and r_enabled and momentum < 0.0,
        }

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._stop_price == 0.0 and self._take_profit_price == 0.0:
            # Restart without bracket state: rebuild the source bracket from the actual fill.
            self._set_brackets(long=is_long, entry=entry)
        if self._bracket_hit(high=high, low=low, long=is_long):
            return True
        pct = float(self.config.fill_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _open_deferred(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(long=side == OrderSide.BUY, entry=price)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open_deferred(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sar.reset()
        self._ema_slow.reset()
        self._sma_fast.reset()
        self._closes.clear()
        self._kc_closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._ranges.clear()
        self._sqz_linreg_inputs.clear()
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
