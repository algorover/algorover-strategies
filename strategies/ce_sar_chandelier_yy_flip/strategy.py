from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _vwma(values: deque[float], volumes: deque[float]) -> float | None:
    if not values or len(values) != len(volumes):
        return None
    vol_sum = sum(volumes)
    if vol_sum <= 0.0:
        return sum(values) / len(values)
    return sum(v * vol for v, vol in zip(values, volumes, strict=True)) / vol_sum


class _FeBinSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.uptrend = True
        self.ep: float | None = None
        self.af = start
        self.next_bar_sar: float | None = None
        self._bar_index = -1
        self._prev_low = 0.0
        self._prev_high = 0.0
        self._prev_close = 0.0
        self._low_m2 = 0.0
        self._high_m2 = 0.0
        self.long_sar = False
        self.short_sar = False

    def on_bar(self, high: float, low: float, close: float) -> bool:
        self._bar_index += 1
        if self._bar_index == 0:
            self._prev_low = low
            self._prev_high = high
            self._prev_close = close
            return False

        first_trend_bar = False
        sar = self.next_bar_sar
        if self._bar_index == 1:
            if close > self._prev_close:
                self.uptrend = True
                self.ep = high
                prev_sar = self._prev_low
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = self._prev_high
                prev_ep = low
            first_trend_bar = True
            sar = prev_sar + self._start * (prev_ep - prev_sar)
        elif sar is not None:
            if self.uptrend:
                if sar > low:
                    first_trend_bar = True
                    self.uptrend = False
                    sar = max(self.ep if self.ep is not None else high, high)
                    self.ep = low
                    self.af = self._start
            else:
                if sar < high:
                    first_trend_bar = True
                    self.uptrend = True
                    sar = min(self.ep if self.ep is not None else low, low)
                    self.ep = high
                    self.af = self._start

        if not first_trend_bar and sar is not None and self.ep is not None:
            if self.uptrend:
                if high > self.ep:
                    self.ep = high
                    self.af = min(self.af + self._increment, self._maximum)
            else:
                if low < self.ep:
                    self.ep = low
                    self.af = min(self.af + self._increment, self._maximum)

        if sar is not None:
            if self.uptrend:
                sar = min(sar, self._prev_low)
                if self._bar_index > 1:
                    sar = min(sar, self._low_m2)
            else:
                sar = max(sar, self._prev_high)
                if self._bar_index > 1:
                    sar = max(sar, self._high_m2)

        if sar is not None and self.ep is not None:
            self.next_bar_sar = sar + self.af * (self.ep - sar)

        if self.uptrend:
            self.short_sar = False
            self.long_sar = True
        else:
            self.long_sar = False
            self.short_sar = True

        self._low_m2 = self._prev_low
        self._high_m2 = self._prev_high
        self._prev_low = low
        self._prev_high = high
        self._prev_close = close
        return self.next_bar_sar is not None and self._bar_index >= 1


class CeSarChandelierYyFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    chandelier_atr_period: PositiveInt = 1
    chandelier_atr_mult: PositiveFloat = 1.1
    trend_length: PositiveInt = 80
    stop_loss_mult_pct: PositiveFloat = 0.1
    use_take_profit: bool = True
    use_stop_loss: bool = True
    reset_after_entry: bool = True
    order_fraction: PositiveFloat = 0.30
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 120


class CeSarChandelierYyFlip(Strategy):
    """Chandelier exit gated by Parabolic SAR plus YY purchase-zone flip.

    FMZ index 3939 (Multi-indicator-Quant-Trading-Strategy.md). Chandelier ``dir``
    with ``longSar``/``shortSar`` flags opens long/short; YY zone crossover entries
    and basis/stop/take-profit closes run in parallel. ZLSMA/SHC plots are omitted.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-18: Chandelier extremums use ``close`` (Pine ``useClose`` default);
    ``avgVol`` VWMA window matches Pine ``lenYY`` not the 3-bar midVol window.
    """

    def __init__(self, config: CeSarChandelierYyFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _FeBinSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        trend_len = int(config.trend_length)
        self._highs: deque[float] = deque(maxlen=trend_len)
        self._lows: deque[float] = deque(maxlen=trend_len)
        self._volumes: deque[float] = deque(maxlen=trend_len)
        self._mid_spreads: deque[float] = deque(maxlen=trend_len)
        self._mid_vol_smoothed: deque[float] = deque(maxlen=trend_len)
        self._vol_smoothed_window: deque[float] = deque(maxlen=3)
        self._vol_avg_window: deque[float] = deque(maxlen=trend_len)
        self._mid_ema: float | None = None
        self._ch_dir = 1
        self._long_stop_prev = 0.0
        self._short_stop_prev = 0.0
        self._ch_long_opened = False
        self._ch_short_opened = False
        self._atr_prev_close: float | None = None
        self._long_available = True
        self._short_available = True
        self._long_take_profit_available = False
        self._short_take_profit_available = False
        self._prev_purchase_close: float | None = None
        self._prev_exit_close: float | None = None
        self._prev_zone_low = 0.0
        self._prev_zone_high = 0.0
        self._prev_zone_basis = 0.0
        self._prev_stop_low = 0.0
        self._prev_stop_high = 0.0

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
        (
            ch_long,
            ch_short,
            yy_long,
            yy_short,
            yy_close_long,
            yy_close_short,
            close,
        ) = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if yy_close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if yy_close_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        if ch_long or yy_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not self.portfolio.is_net_long(trade_id):
                self._enter(OrderSide.BUY, close)
        elif ch_short or yy_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not self.portfolio.is_net_short(trade_id):
                self._enter(OrderSide.SELL, close)

    def _highest(self) -> float | None:
        if len(self._highs) < self._highs.maxlen:
            return None
        return max(self._highs)

    def _lowest(self) -> float | None:
        if len(self._lows) < self._lows.maxlen:
            return None
        return min(self._lows)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        trend_len = int(self.config.trend_length)

        sar_ready = self._sar.on_bar(high, low, close)
        self._update_chandelier(high, low, close)

        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        highest = self._highest()
        lowest = self._lowest()
        if highest is None or lowest is None:
            return None

        mid_high_series = list(self._highs)
        mid_low_series = list(self._lows)
        mid_high = _vwma(deque(mid_high_series, maxlen=trend_len), deque(list(self._volumes), maxlen=trend_len))
        mid_low = _vwma(deque(mid_low_series, maxlen=trend_len), deque(list(self._volumes), maxlen=trend_len))
        if mid_high is None or mid_low is None:
            return None
        mid = (mid_high + mid_low) / 2.0
        self._mid_ema = _ema_next(self._mid_ema, mid, trend_len)
        mid_smoothed = self._mid_ema

        self._vol_avg_window.append(volume)
        avg_vol = _vwma(self._vol_avg_window, self._vol_avg_window)
        if avg_vol is None or avg_vol <= 0.0:
            return None
        vol_diff = volume / avg_vol
        mid_vol = mid_smoothed * vol_diff
        self._vol_smoothed_window.append(mid_vol)
        mid_vol_smoothed = _vwma(self._vol_smoothed_window, self._vol_smoothed_window)
        if mid_vol_smoothed is None:
            return None

        self._mid_spreads.append(mid_high - mid_low)
        if len(self._mid_spreads) < trend_len:
            return None
        mid_difference = sum(self._mid_spreads) / len(self._mid_spreads)

        self._mid_vol_smoothed.append(mid_vol_smoothed)
        if len(self._mid_vol_smoothed) < trend_len:
            return None
        rsi_window = list(self._mid_vol_smoothed)[-trend_len:]
        gains = 0.0
        losses = 0.0
        for i in range(1, len(rsi_window)):
            change = rsi_window[i] - rsi_window[i - 1]
            gains += max(change, 0.0)
            losses += max(-change, 0.0)
        if losses == 0.0:
            mid_rsi = 1.0
        elif gains == 0.0:
            mid_rsi = 0.0
        else:
            rs = gains / losses
            mid_rsi = (100.0 - 100.0 / (1.0 + rs)) * 0.01

        mid_add = mid_rsi * mid_difference
        zone_high = mid_smoothed + mid_add
        zone_low = mid_smoothed - mid_add
        zone_basis = (zone_high + zone_low) / 2.0
        sl_mult = float(self.config.stop_loss_mult_pct) * 0.01
        stop_high = zone_high * (1.0 + sl_mult)
        stop_low = zone_low * (1.0 - sl_mult)

        prev_p = self._prev_purchase_close
        prev_e = self._prev_exit_close
        prev_zone_low = self._prev_zone_low
        prev_zone_high = self._prev_zone_high
        prev_basis = self._prev_zone_basis
        prev_stop_low = self._prev_stop_low
        prev_stop_high = self._prev_stop_high

        ch_long = ch_short = yy_long = yy_short = False
        yy_close_long = yy_close_short = False

        if trade and sar_ready and prev_p is not None and prev_e is not None:
            if self._ch_dir == 1 and self._sar.long_sar and not self._ch_long_opened:
                ch_long = True
                self._ch_long_opened = True
                self._ch_short_opened = False
            if self._ch_dir == -1 and self._sar.short_sar and not self._ch_short_opened:
                ch_short = True
                self._ch_short_opened = True
                self._ch_long_opened = False

            long_entry = _crossed_under(prev_p, prev_zone_low, close, zone_low)
            long_start = _crossed_over(prev_p, prev_zone_low, close, zone_low) and self._long_available
            if _crossed_under(prev_p, prev_zone_high, close, zone_high) or (
                self.config.use_stop_loss and _crossed_under(prev_e, prev_stop_low, close, stop_low)
            ) or (self.config.reset_after_entry and long_entry):
                self._long_available = True
            elif long_start:
                self._long_available = False

            short_entry = _crossed_over(prev_p, prev_zone_high, close, zone_high)
            short_start = _crossed_under(prev_p, prev_zone_high, close, zone_high) and self._short_available
            if _crossed_over(prev_p, prev_zone_low, close, zone_low) or (
                self.config.use_stop_loss and _crossed_over(prev_e, prev_stop_high, close, stop_high)
            ) or (self.config.reset_after_entry and short_entry):
                self._short_available = True
            elif short_start:
                self._short_available = False

            if _crossed_over(prev_e, prev_zone_high, close, zone_high):
                self._long_take_profit_available = True
            long_end = _crossed_over(prev_e, prev_zone_high, close, zone_high)
            long_stop = _crossed_under(prev_e, prev_stop_low, close, stop_low)
            long_tp = (
                self.config.use_take_profit
                and _crossed_under(prev_e, prev_basis, close, zone_basis)
                and self._long_take_profit_available
            )
            if long_end:
                self._long_take_profit_available = False

            if _crossed_under(prev_e, prev_basis, close, zone_basis):
                self._short_take_profit_available = True
            short_end = _crossed_under(prev_e, prev_zone_low, close, zone_low)
            short_stop = _crossed_over(prev_e, prev_stop_high, close, stop_high)
            short_tp = (
                self.config.use_take_profit
                and _crossed_over(prev_e, prev_basis, close, zone_basis)
                and self._short_take_profit_available
            )
            if short_end:
                self._short_take_profit_available = False

            yy_long = long_start
            yy_short = short_start
            yy_close_long = long_end or (self.config.use_stop_loss and long_stop) or long_tp
            yy_close_short = short_end or (self.config.use_stop_loss and short_stop) or short_tp

        self._prev_purchase_close = close
        self._prev_exit_close = close
        self._prev_zone_low = zone_low
        self._prev_zone_high = zone_high
        self._prev_zone_basis = zone_basis
        self._prev_stop_low = stop_low
        self._prev_stop_high = stop_high

        if not trade:
            return False, False, False, False, False, False, close
        return ch_long, ch_short, yy_long, yy_short, yy_close_long, yy_close_short, close

    def _update_chandelier(self, high: float, low: float, close: float) -> None:
        period = int(self.config.chandelier_atr_period)
        mult = float(self.config.chandelier_atr_mult)
        prev_close = self._atr_prev_close
        if prev_close is None:
            self._atr_prev_close = close
            return
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        atr = mult * tr
        long_stop = close - atr
        long_stop_prev = self._long_stop_prev if self._long_stop_prev else long_stop
        if prev_close > long_stop_prev:
            long_stop = max(long_stop, long_stop_prev)
        short_stop = close + atr
        short_stop_prev = self._short_stop_prev if self._short_stop_prev else short_stop
        if prev_close < short_stop_prev:
            short_stop = min(short_stop, short_stop_prev)
        if close > short_stop_prev:
            self._ch_dir = 1
        elif close < long_stop_prev:
            self._ch_dir = -1
        self._long_stop_prev = long_stop
        self._short_stop_prev = short_stop
        self._atr_prev_close = close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="ce-sar-chandelier-yy-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="ce-sar-chandelier-yy-flip", instrument_id=str(self.config.instrument_id),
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
        self._ch_long_opened = False
        self._ch_short_opened = False
