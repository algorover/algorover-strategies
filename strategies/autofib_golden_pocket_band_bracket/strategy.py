from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


@dataclass
class _TierSignals:
    uptrend: bool
    downtrend: bool
    sideways: bool
    current_ema: float
    buy_alert: bool
    sell_alert: bool


class _FibTier:
    def __init__(
        self,
        *,
        lookback: int,
        ema_len: int,
        fib_bull: float,
        fib_bear: float,
        enable_bull: bool,
        enable_bear: bool,
        avg_len: int,
        avg_is_close: bool,
        sell_sma_len: int,
        low_gap_window: int,
        low_gap_pct: float,
        high_gap_window: int,
        high_sell_window: int | None = None,
        high_gap_pct: float,
        fresh_bars: int,
    ) -> None:
        self.lookback = lookback
        self.fib_bull = fib_bull
        self.fib_bear = fib_bear
        self.enable_bull = enable_bull
        self.enable_bear = enable_bear
        self._avg_is_close = avg_is_close
        self.low_gap_window = low_gap_window
        self.low_gap_pct = low_gap_pct
        self.high_gap_window = high_gap_window
        self.high_sell_window = high_sell_window or high_gap_window
        self.high_gap_pct = high_gap_pct
        self.fresh_bars = fresh_bars
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._bull_ema = ExponentialMovingAverage(ema_len)
        self._bear_ema = ExponentialMovingAverage(ema_len)
        self._avg_ema = ExponentialMovingAverage(avg_len)
        self._sell_sma: deque[float] = deque(maxlen=sell_sma_len)
        self._ema_history: deque[float] = deque(maxlen=max(low_gap_window, high_gap_window))
        self._low_history: deque[float] = deque(maxlen=low_gap_window)
        self._high_history: deque[float] = deque(
            maxlen=max(high_gap_window, self.high_sell_window),
        )
        self._prev_bull_ema: float | None = None
        self._prev_bear_ema: float | None = None
        self._bars_since_downtrend = 10_000
        self._bars_since_uptrend = 10_000
        self._prev_low: float | None = None

    def update(self, *, high: float, low: float, close: float) -> _TierSignals | None:
        self._highs.append(high)
        self._lows.append(low)
        self._sell_sma.append(high)
        self._low_history.append(low)
        self._high_history.append(high)
        if len(self._highs) < self.lookback or len(self._lows) < self.lookback:
            self._prev_low = low
            return None
        swing_high = max(self._highs)
        swing_low = min(self._lows)
        span = swing_high - swing_low
        bull_fib = (span * (1.0 - self.fib_bull) + swing_low) if self.enable_bull else None
        bear_fib = (span * (1.0 - self.fib_bear) + swing_low) if self.enable_bear else None
        bull_val = self._bull_ema.update_raw(bull_fib) if bull_fib is not None else None
        bear_val = self._bear_ema.update_raw(bear_fib) if bear_fib is not None else None
        if not self._bull_ema.initialized:
            self._prev_low = low
            return None
        bull_val = self._bull_ema.value
        bear_val = self._bear_ema.value if self._bear_ema.initialized else None
        if bear_val is None:
            bear_val = bull_val
            bear_change = bull_change = (
                bull_val - self._prev_bull_ema if self._prev_bull_ema is not None else 0.0
            )
        else:
            bull_change = bull_val - self._prev_bull_ema if self._prev_bull_ema is not None else 0.0
            bear_change = bear_val - self._prev_bear_ema if self._prev_bear_ema is not None else 0.0
        uptrend = bull_change > 0.0 or bear_change > 0.0
        sideways = bull_change == 0.0 or bear_change == 0.0
        downtrend = bull_change < 0.0 or bear_change < 0.0
        if downtrend:
            self._bars_since_downtrend = 0
        else:
            self._bars_since_downtrend += 1
        if uptrend:
            self._bars_since_uptrend = 0
        else:
            self._bars_since_uptrend += 1
        if uptrend or sideways:
            current_ema = bull_val
        else:
            current_ema = bear_val
        self._ema_history.append(current_ema)
        src = close if self._avg_is_close else low
        self._avg_ema.update_raw(src)
        sell_avg = (
            sum(self._sell_sma) / len(self._sell_sma) if len(self._sell_sma) == self._sell_sma.maxlen else None
        )
        buy_alert = sell_alert = False
        if (
            self.enable_bull
            and self._avg_ema.initialized
            and len(self._ema_history) >= self.low_gap_window
            and len(self._low_history) >= self.low_gap_window
        ):
            ema_min = min(self._ema_history)
            low_min = min(self._low_history)
            low_gap_ok = (ema_min - low_min) < close * self.low_gap_pct
            trend_fresh = self._bars_since_downtrend > self.fresh_bars
            avg_above = self._avg_ema.value > current_ema
            was_below = low < current_ema
            above = close > current_ema
            buy_alert = trend_fresh and low_gap_ok and avg_above and was_below and above
        if (
            self.enable_bear
            and sell_avg is not None
            and len(self._ema_history) >= self.high_gap_window
            and len(self._high_history) >= self.high_gap_window
        ):
            high_window = list(self._high_history)[-self.high_sell_window :]
            high_max = max(high_window) if high_window else max(self._high_history)
            ema_max = max(list(self._ema_history)[-self.high_gap_window :])
            high_gap_ok = (high_max - ema_max) < close * self.high_gap_pct
            bear_fresh = self._bars_since_uptrend > self.fresh_bars
            avg_below = sell_avg < current_ema
            was_above = high > current_ema
            below = close < current_ema
            sell_alert = avg_below and high_gap_ok and bear_fresh and was_above and below
        self._prev_bull_ema = bull_val
        self._prev_bear_ema = bear_val
        self._prev_low = low
        return _TierSignals(
            uptrend=uptrend,
            downtrend=downtrend,
            sideways=sideways,
            current_ema=current_ema,
            buy_alert=buy_alert,
            sell_alert=sell_alert,
        )


class AutofibGoldenPocketBandBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    strong_lookback: PositiveInt = 400
    strong_ema_len: PositiveInt = 120
    strong_fib_bull: PositiveFloat = 0.236
    middle_lookback: PositiveInt = 900
    middle_ema_len: PositiveInt = 400
    middle_fib_bull: PositiveFloat = 0.618
    middle_fib_bear: PositiveFloat = 0.382
    sideways_lookback: PositiveInt = 4000
    sideways_ema_len: PositiveInt = 150
    sideways_fib_bull: PositiveFloat = 0.6
    sideways_fib_bear: PositiveFloat = 0.5
    sl_low_lookback: PositiveInt = 5
    sl_low_offset_pct: PositiveFloat = 0.014
    long_take_profit_pct: PositiveFloat = 0.04
    short_take_profit_pct: PositiveFloat = 0.016
    sl_active_bars: PositiveInt = 2
    warmup_days: PositiveInt = 30


class AutofibGoldenPocketBandBracket(Strategy):
    """Auto Fib golden-pocket EMA reclaim entries with low/high bracket exits.

    FMZ index 5229 (Adaptive-Multi-Timeframe-Fibonacci-Retracement-Trading-Strategy.md).
    Three fib EMA tiers (strong/middle/sideways) generate reclaim long/short alerts gated
    by combined EMA regime flags. Default Pine SL uses rolling low/high offset (1.4%) for
    two bars after entry plus 4%/1.6% take profit. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``.
    Review 2026-08-20: sideways sell high gap uses high(20) vs EMA high(15).
    """

    def __init__(self, config: AutofibGoldenPocketBandBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._strong = _FibTier(
            lookback=int(config.strong_lookback),
            ema_len=int(config.strong_ema_len),
            fib_bull=float(config.strong_fib_bull),
            fib_bear=0.382,
            enable_bull=True,
            enable_bear=False,
            avg_len=10,
            avg_is_close=False,
            sell_sma_len=10,
            low_gap_window=15,
            low_gap_pct=0.005,
            high_gap_window=15,
            high_gap_pct=0.005,
            fresh_bars=50,
        )
        self._middle = _FibTier(
            lookback=int(config.middle_lookback),
            ema_len=int(config.middle_ema_len),
            fib_bull=float(config.middle_fib_bull),
            fib_bear=float(config.middle_fib_bear),
            enable_bull=True,
            enable_bear=True,
            avg_len=20,
            avg_is_close=True,
            sell_sma_len=9,
            low_gap_window=10,
            low_gap_pct=0.0065,
            high_gap_window=10,
            high_gap_pct=0.0065,
            fresh_bars=50,
        )
        self._sideways = _FibTier(
            lookback=int(config.sideways_lookback),
            ema_len=int(config.sideways_ema_len),
            fib_bull=float(config.sideways_fib_bull),
            fib_bear=float(config.sideways_fib_bear),
            enable_bull=True,
            enable_bear=True,
            avg_len=80,
            avg_is_close=False,
            sell_sma_len=20,
            low_gap_window=150,
            low_gap_pct=0.0065,
            high_gap_window=15,
            high_sell_window=20,
            high_gap_pct=0.0065,
            fresh_bars=50,
        )
        self._recent_lows: deque[float] = deque(maxlen=int(config.sl_low_lookback))
        self._recent_highs: deque[float] = deque(maxlen=int(config.sl_low_lookback))
        self._bars_since_entry = 999
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_is_long = True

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        long_sig, short_sig, close, high, low = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._bars_since_entry < int(self.config.sl_active_bars):
                if is_long and self._recent_lows:
                    self._stop_price = min(self._recent_lows) * (1.0 - float(self.config.sl_low_offset_pct))
                if is_short and self._recent_highs:
                    self._stop_price = max(self._recent_highs) * (1.0 + float(self.config.sl_low_offset_pct))
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False
            else:
                self._bars_since_entry += 1

        if self._has_pending():
            return

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close, long=True)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close, long=False)

    def _regime_flags(
        self,
        strong: _TierSignals,
        middle: _TierSignals,
        sideways: _TierSignals,
    ) -> tuple[bool, bool, bool, bool, bool]:
        all_trend_or_side = (
            (middle.sideways or strong.sideways or sideways.sideways)
            or (
                (strong.uptrend or middle.uptrend or sideways.uptrend)
                and not (middle.downtrend or strong.downtrend or sideways.downtrend)
            )
        )
        all_down = middle.downtrend and strong.downtrend and sideways.downtrend
        mid_side_trend_or_side = (
            (middle.sideways or sideways.sideways)
            or (
                (middle.uptrend or sideways.uptrend)
                and not (middle.downtrend or sideways.downtrend)
            )
        )
        mid_side_down = middle.downtrend and sideways.downtrend
        sideways_up = sideways.sideways or (
            sideways.uptrend and not sideways.downtrend
        )
        return all_trend_or_side, all_down, mid_side_trend_or_side, mid_side_down, sideways_up

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._recent_lows.append(low)
        self._recent_highs.append(high)
        strong = self._strong.update(high=high, low=low, close=close)
        middle = self._middle.update(high=high, low=low, close=close)
        sideways = self._sideways.update(high=high, low=low, close=close)
        if strong is None or middle is None or sideways is None:
            return None
        (
            all_trend_or_side,
            all_down,
            mid_side_trend_or_side,
            mid_side_down,
            sideways_up,
        ) = self._regime_flags(strong, middle, sideways)
        strong_buy = strong.buy_alert and all_trend_or_side
        middle_buy = middle.buy_alert and mid_side_trend_or_side
        sideways_buy = sideways.buy_alert and sideways_up
        strong_sell = (
            strong.sell_alert and all_down and not all_trend_or_side
        )
        middle_sell = (
            middle.sell_alert and mid_side_down and not mid_side_trend_or_side
        )
        sideways_sell = sideways.sell_alert and sideways.downtrend and not sideways_up
        long_sig = strong_buy or middle_buy or sideways_buy
        short_sig = strong_sell or middle_sell or sideways_sell
        if not trade:
            return None
        return long_sig, short_sig, close, high, low

    def _enter(self, side: OrderSide, price: float, *, long: bool) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=self.config.max_equivalent_leverage,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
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
                strategy_slug="autofib-golden-pocket-band-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="autofib-golden-pocket-band-bracket",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        tp_pct = (
            float(self.config.long_take_profit_pct)
            if long
            else float(self.config.short_take_profit_pct)
        )
        if long:
            self._stop_price = min(self._recent_lows) * (1.0 - float(self.config.sl_low_offset_pct))
            self._take_profit_price = price * (1.0 + tp_pct)
        else:
            self._stop_price = max(self._recent_highs) * (1.0 + float(self.config.sl_low_offset_pct))
            self._take_profit_price = price * (1.0 - tp_pct)
        self._entry_is_long = long
        self._bars_since_entry = 0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bars_since_entry = 999

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._recent_lows.clear()
        self._recent_highs.clear()
        self._clear_brackets()
