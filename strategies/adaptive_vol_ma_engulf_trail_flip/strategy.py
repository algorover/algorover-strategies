from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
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


class AdaptiveVolMaEngulfTrailFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    filter_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 19
    atr_period: PositiveInt = 10
    use_patterns: bool = True
    pattern_lookback: PositiveInt = 19
    use_trend_filter: bool = True
    min_volume: PositiveFloat = 10.0
    volatility_threshold: PositiveFloat = 0.01
    trading_start_hour: int = 9
    trading_end_hour: int = 16
    signal_priority_ma: bool = True
    fixed_stop_atr_mult: PositiveFloat = 1.3
    profit_target_atr_mult: PositiveFloat = 1.2
    trail_offset_atr_mult: PositiveFloat = 0.5
    trail_points_atr_mult: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30


class AdaptiveVolMaEngulfTrailFlip(Strategy):
    """Adaptive-volatility SMA stack with engulfing filter and ATR trail exits.

    FMZ index 5248 (Adaptive-Volatility-Multi-Indicator-Trend-Following-Trading-System.md /
    DAFE). Volatility shrinks SMA lengths; MA-priority entries with optional engulfing
    patterns, volume spike, UTC hour window, and 15m trend filter. ATR fixed stop on
    entry bar then stop/limit/trail bundle. RSI and DCA default off. Source ``period: 1h``
    plus ``request.security(..., '15', ...)`` → ``1-HOUR`` and ``15-MINUTE`` feeds.

    Changelog 2026-08-20: engulf lookback+strength, patternConflict blocks all entries,
    fixed stop recalculated each bar like Pine.
    """

    def __init__(self, config: AdaptiveVolMaEngulfTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.filter_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.filter_bar_spec}",
        )
        self._atr = _WilderRma(int(config.atr_period))
        self._prev_close: float | None = None
        self._closes: deque[float] = deque(maxlen=512)
        self._opens: deque[float] = deque(maxlen=512)
        self._highs: deque[float] = deque(maxlen=512)
        self._lows: deque[float] = deque(maxlen=512)
        self._volumes: deque[float] = deque(maxlen=20)
        self._ranges: deque[float] = deque(maxlen=20)
        self._bars_since_bull_engulf = 10_000
        self._bars_since_bear_engulf = 10_000
        self._filter_fast_closes: deque[float] = deque(maxlen=int(config.slow_length) + 2)
        self._filter_slow_closes: deque[float] = deque(maxlen=int(config.slow_length) + 2)
        self._trend_15m = 0
        self._bar_index = 0
        self._entry_bar_index = -1
        self._fixed_stop = 0.0
        self._profit_target = 0.0
        self._trail_stop = 0.0
        self._trail_armed = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.filter_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.filter_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.filter_bar_type:
                self._advance_filter(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.filter_bar_type:
            self._advance_filter(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long or is_short:
            self._manage_exits(is_long=is_long, is_short=is_short, close=close, high=high, low=low)
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)

        long_sig, short_sig = self._advance_signal(bar, trade=True)
        if self._has_pending() or is_long or is_short:
            return
        if long_sig and not short_sig:
            self._enter(OrderSide.BUY, close, high=high, low=low)
        elif short_sig and not long_sig:
            self._enter(OrderSide.SELL, close, high=high, low=low)

    def _advance_filter(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._filter_fast_closes.append(close)
        self._filter_slow_closes.append(close)
        fast_len = int(self.config.fast_length)
        slow_len = int(self.config.slow_length)
        if len(self._filter_fast_closes) < fast_len or len(self._filter_slow_closes) < slow_len:
            return
        fast_ma = sum(list(self._filter_fast_closes)[-fast_len:]) / fast_len
        slow_ma = sum(list(self._filter_slow_closes)[-slow_len:]) / slow_len
        if fast_ma > slow_ma:
            self._trend_15m = 1
        elif fast_ma < slow_ma:
            self._trend_15m = -1
        else:
            self._trend_15m = 0

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        self._bar_index += 1
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close

        self._opens.append(open_)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._volumes.append(volume)
        self._ranges.append(high - low)

        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr_val = self._atr.update(tr)
        self._prev_close = close

        if atr_val is None or len(self._closes) < int(self.config.slow_length) + 2:
            return False, False

        volatility = atr_val / close if close > 0.0 else 0.0
        fast_len = max(1, round(int(self.config.fast_length) / (1.0 + volatility)))
        slow_len = max(1, round(int(self.config.slow_length) / (1.0 + volatility)))
        closes = list(self._closes)
        fast_ma = sum(closes[-fast_len:]) / fast_len
        slow_ma = sum(closes[-slow_len:]) / slow_len

        volume_ok = volume >= float(self.config.min_volume)
        vol_sma = sum(self._volumes) / len(self._volumes) if self._volumes else 0.0
        volume_spike = volume > 1.2 * vol_sma if vol_sma > 0.0 else False
        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).hour
        time_window = (
            int(self.config.trading_start_hour)
            <= hour
            <= int(self.config.trading_end_hour)
        )
        volatility_ok = volatility <= float(self.config.volatility_threshold)

        bull_pattern, bear_pattern, pattern_conflict = self._pattern_state()
        if pattern_conflict:
            return False, False

        trend_long_ok = not self.config.use_trend_filter or self._trend_15m >= 0
        trend_short_ok = not self.config.use_trend_filter or self._trend_15m <= 0
        bull_ma = (
            close > fast_ma
            and fast_ma > slow_ma
            and prev_close is not None
            and close > prev_close
            and trend_long_ok
        )
        bear_ma = (
            close < fast_ma
            and fast_ma < slow_ma
            and prev_close is not None
            and close < prev_close
            and trend_short_ok
        )

        if self.config.use_patterns:
            bull_pattern = bull_pattern and not pattern_conflict
            bear_pattern = bear_pattern and not pattern_conflict
        else:
            bull_pattern = bear_pattern = False

        if self.config.signal_priority_ma:
            long_condition = bull_ma or (not bear_ma and bull_pattern)
            short_condition = bear_ma or (not bull_ma and bear_pattern)
        else:
            long_condition = bull_pattern or (not bear_pattern and bull_ma)
            short_condition = bear_pattern or (not bull_pattern and bear_ma)

        long_condition = (
            long_condition
            and volume_ok
            and volume_spike
            and time_window
            and volatility_ok
        )
        short_condition = (
            short_condition
            and volume_ok
            and volume_spike
            and time_window
            and volatility_ok
        )

        if not trade:
            return False, False
        return long_condition, short_condition

    def _raw_engulf_flags(self) -> tuple[bool, bool]:
        if len(self._opens) < 2:
            return False, False
        o1 = self._opens[-2]
        c1 = self._closes[-2]
        o0 = self._opens[-1]
        c0 = self._closes[-1]
        bull = (
            c1 < o1
            and c0 > o0
            and o0 < c1
            and c0 > o1
            and (c0 - o0) > (o1 - c1) * 0.8
        )
        bear = (
            c1 > o1
            and c0 < o0
            and o0 > c1
            and c0 < o1
            and (o0 - c0) > (c1 - o1) * 0.8
        )
        return bull, bear

    def _pattern_strength(self, *, is_bull: bool) -> int:
        if not self._volumes or not self._ranges:
            return 0
        vol_sma = sum(self._volumes) / len(self._volumes)
        range_sma = sum(self._ranges) / len(self._ranges)
        volume_strength = 1 if self._volumes[-1] > vol_sma else 0
        range_strength = 1 if self._ranges[-1] > range_sma else 0
        combo = volume_strength + range_strength
        return combo if is_bull else -combo

    def _pattern_state(self) -> tuple[bool, bool, bool]:
        if not self.config.use_patterns or len(self._opens) < 2:
            return False, False, False

        bull_raw, bear_raw = self._raw_engulf_flags()
        if bull_raw and self._pattern_strength(is_bull=True) >= 1:
            self._bars_since_bull_engulf = 0
        else:
            self._bars_since_bull_engulf += 1

        if bear_raw and self._pattern_strength(is_bull=False) <= -1:
            self._bars_since_bear_engulf = 0
        else:
            self._bars_since_bear_engulf += 1

        lookback = int(self.config.pattern_lookback)
        bull_occurred = self._bars_since_bull_engulf <= lookback
        bear_occurred = self._bars_since_bear_engulf <= lookback
        return bull_occurred, bear_occurred, bull_occurred and bear_occurred

    def _manage_exits(
        self,
        *,
        is_long: bool,
        is_short: bool,
        close: float,
        high: float,
        low: float,
    ) -> None:
        trade_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=trade_id)
        if not positions:
            return
        avg_px = float(positions[0].avg_px_open)
        atr_val = self._atr.value
        if atr_val <= 0.0:
            return

        stop_mult = float(self.config.fixed_stop_atr_mult)
        target_mult = float(self.config.profit_target_atr_mult)
        if is_long:
            self._fixed_stop = avg_px - atr_val * stop_mult
            self._profit_target = avg_px + atr_val * target_mult
        elif is_short:
            self._fixed_stop = avg_px + atr_val * stop_mult
            self._profit_target = avg_px - atr_val * target_mult

        if self._bar_index == self._entry_bar_index:
            if is_long and low <= self._fixed_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_exit_state()
            elif is_short and high >= self._fixed_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_exit_state()
            return

        profit = (close - avg_px) if is_long else (avg_px - close)
        trail_mult = float(self.config.trail_points_atr_mult)
        if profit > atr_val:
            trail_mult = 0.3
        elif profit > atr_val * 0.66:
            trail_mult = 0.4
        trail_offset = atr_val * float(self.config.trail_offset_atr_mult)
        trail_points = atr_val * trail_mult

        if is_long:
            if high >= self._profit_target or low <= self._fixed_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_exit_state()
                return
            if profit > trail_points:
                candidate = high - trail_offset
                self._trail_stop = max(self._trail_stop, candidate) if self._trail_armed else candidate
                self._trail_armed = True
            if self._trail_armed and low <= self._trail_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_exit_state()
        elif is_short:
            if low <= self._profit_target or high >= self._fixed_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_exit_state()
                return
            if profit > trail_points:
                candidate = low + trail_offset
                self._trail_stop = min(self._trail_stop, candidate) if self._trail_armed else candidate
                self._trail_armed = True
            if self._trail_armed and high >= self._trail_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_exit_state()

    def _enter(self, side: OrderSide, close: float, *, high: float, low: float) -> None:
        atr_val = self._atr.value
        if atr_val <= 0.0:
            return
        qty = self._qty(close)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._entry_bar_index = self._bar_index
        mult = float(self.config.fixed_stop_atr_mult)
        target_mult = float(self.config.profit_target_atr_mult)
        if side == OrderSide.BUY:
            self._fixed_stop = close - atr_val * mult
            self._profit_target = close + atr_val * target_mult
            self._trail_stop = low
        else:
            self._fixed_stop = close + atr_val * mult
            self._profit_target = close - atr_val * target_mult
            self._trail_stop = high
        self._trail_armed = False

    def _clear_exit_state(self) -> None:
        self._entry_bar_index = -1
        self._fixed_stop = 0.0
        self._profit_target = 0.0
        self._trail_stop = 0.0
        self._trail_armed = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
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
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-vol-ma-engulf-trail-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-vol-ma-engulf-trail-flip",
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
        self.unsubscribe_bars(self.filter_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._prev_close = None
        self._closes.clear()
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._ranges.clear()
        self._bars_since_bull_engulf = 10_000
        self._bars_since_bear_engulf = 10_000
        self._filter_fast_closes.clear()
        self._filter_slow_closes.clear()
        self._trend_15m = 0
        self._bar_index = 0
        self._clear_exit_state()
