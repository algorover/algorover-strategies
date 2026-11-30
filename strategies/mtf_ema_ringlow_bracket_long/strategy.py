from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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

STRATEGY_SLUG = "mtf-ema-ringlow-bracket-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfEmaRinglowBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    monthly_bar_spec: str = "1-MONTH-LAST-EXTERNAL"
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 8
    slow_ema_length: PositiveInt = 21
    filter_ema_length: PositiveInt = 50
    trend_ema_length: PositiveInt = 200
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    relaxed_entry_rules: bool = False
    warmup_days: PositiveInt = 730
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEmaRinglowBracketLong(Strategy):
    """Multi-timeframe EMA alignment with ring-low pullback and percent bracket.

    FMZ index 5440 (趋势追踪型EMA突破策略Trend-Tracking-EMA-Breakout-Strategy.md).
    Monthly/weekly/daily EMA(8/21) alignment, bullish HTF candles, daily EMA50>200,
    ring-low touch on prior EMA8, pullback-failure close, and three-day EMA8>EMA21
    stack; long with 10% TP/SL bracket. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; monthly/weekly ``request.security`` → native HTF bars.
    2026-08-21 review: ``warmup_days`` raised to 730 so monthly EMA(21) can
    initialize; week/month candle direction now tracks developing O/C on each
    daily bar (Pine ``request.security`` with lookahead), not only completed HTF bars.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    Bracket exits latch reduce-only closes until actually flat with nothing pending. A long
    without bracket state (restart) rebuilds the percent bracket from ``avg_px_open``; a
    long without a strategy position record, or an unexpected short, is closed.
    """

    def __init__(self, config: MtfEmaRinglowBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.monthly_bar_type = _derive_bar_type(config.instrument_id, config.monthly_bar_spec)
        self.weekly_bar_type = _derive_bar_type(config.instrument_id, config.weekly_bar_spec)
        fast = int(config.fast_ema_length)
        slow = int(config.slow_ema_length)
        self._month_fast = ExponentialMovingAverage(fast)
        self._month_slow = ExponentialMovingAverage(slow)
        self._week_fast = ExponentialMovingAverage(fast)
        self._week_slow = ExponentialMovingAverage(slow)
        self._day_fast = ExponentialMovingAverage(fast)
        self._day_slow = ExponentialMovingAverage(slow)
        self._day_filter = ExponentialMovingAverage(int(config.filter_ema_length))
        self._day_trend = ExponentialMovingAverage(int(config.trend_ema_length))
        self._month_open = 0.0
        self._month_close = 0.0
        self._week_open = 0.0
        self._week_close = 0.0
        self._current_week_key: tuple[int, int] | None = None
        self._current_month_key: tuple[int, int] | None = None
        self._highs: deque[float] = deque(maxlen=4)
        self._lows: deque[float] = deque(maxlen=4)
        self._ema8_hist: deque[float] = deque(maxlen=4)
        self._ema21_hist: deque[float] = deque(maxlen=4)
        self._entry_price = 0.0
        self._take_profit = 0.0
        self._stop_loss = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.monthly_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.monthly_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_daily(data, trade=False)
            elif data.bar_type == self.monthly_bar_type:
                self._advance_monthly(data)
            elif data.bar_type == self.weekly_bar_type:
                self._advance_weekly(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.monthly_bar_type:
            self._advance_monthly(bar)
            return
        if bar.bar_type == self.weekly_bar_type:
            self._advance_weekly(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if is_long and self._entry_price <= 0.0 and positions:
            # Restart without bracket state: rebuild the percent bracket from the actual fill.
            self._set_bracket(float(positions[0].avg_px_open))
        # Long-only: an unexpected short or a long without a strategy position record is
        # closed rather than held unprotected.
        risk_hit = is_short or (is_long and (
            not positions
            or self._entry_price <= 0.0
            or high >= self._take_profit
            or low <= self._stop_loss
        ))

        long_sig = self._advance_daily(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        if long_sig is None or self._has_pending() or not long_sig or is_long:
            return
        if self._enter(close):
            self._set_bracket(close)

    def _set_bracket(self, entry: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._entry_price = entry
        self._take_profit = entry * (1.0 + tp)
        self._stop_loss = entry * (1.0 - sl)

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
        self._clear_bracket()
        return False

    def _advance_monthly(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._month_fast.update_raw(close)
        self._month_slow.update_raw(close)

    def _advance_weekly(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._week_fast.update_raw(close)
        self._week_slow.update_raw(close)

    @staticmethod
    def _week_key(ts_ns: int) -> tuple[int, int]:
        dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
        iso = dt.isocalendar()
        return (iso.year, iso.week)

    @staticmethod
    def _month_key(ts_ns: int) -> tuple[int, int]:
        dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
        return (dt.year, dt.month)

    def _update_developing_htf_candles(self, bar: Bar) -> None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        week_key = self._week_key(bar.ts_event)
        month_key = self._month_key(bar.ts_event)
        if week_key != self._current_week_key:
            self._current_week_key = week_key
            self._week_open = open_
        self._week_close = close
        if month_key != self._current_month_key:
            self._current_month_key = month_key
            self._month_open = open_
        self._month_close = close

    def _advance_daily(self, bar: Bar, *, trade: bool) -> bool | None:
        self._update_developing_htf_candles(bar)
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._day_fast.update_raw(close)
        self._day_slow.update_raw(close)
        self._day_filter.update_raw(close)
        self._day_trend.update_raw(close)

        if (
            not self._month_fast.initialized
            or not self._month_slow.initialized
            or not self._week_fast.initialized
            or not self._week_slow.initialized
            or not self._day_fast.initialized
            or not self._day_slow.initialized
            or not self._day_filter.initialized
            or not self._day_trend.initialized
            or len(self._highs) < 4
            or len(self._lows) < 4
        ):
            if self._day_fast.initialized and self._day_slow.initialized:
                self._ema8_hist.append(float(self._day_fast.value))
                self._ema21_hist.append(float(self._day_slow.value))
            return None

        ema8 = float(self._day_fast.value)
        ema21 = float(self._day_slow.value)
        self._ema8_hist.append(ema8)
        self._ema21_hist.append(ema21)
        if len(self._ema8_hist) < 4 or len(self._ema21_hist) < 4:
            return None
        if not trade:
            return None

        ema8_hist = list(self._ema8_hist)
        ema21_hist = list(self._ema21_hist)
        highs = list(self._highs)
        lows = list(self._lows)
        yest_high = highs[-2]
        twoday_high = highs[-3]
        threeday_high = highs[-4]
        yest_low = lows[-2]
        ema8_yest = ema8_hist[-2]
        ema21_yest = ema21_hist[-2]
        ema8_yest1 = ema8_hist[-3]
        ema21_yest1 = ema21_hist[-3]
        ema8_yest2 = ema8_hist[-4]
        ema21_yest2 = ema21_hist[-4]

        monthly_bull = float(self._month_fast.value) > float(self._month_slow.value)
        monthly_price = close > float(self._month_fast.value)
        weekly_bull = float(self._week_fast.value) > float(self._week_slow.value)
        weekly_price = close > float(self._week_fast.value)
        daily_bull1 = float(self._day_filter.value) > float(self._day_trend.value)
        daily_bull2 = ema8 > ema21
        daily_price = close > ema8
        monthly_candle = self._month_close > self._month_open
        weekly_candle = self._week_close > self._week_open
        daily_candle = close > open_
        ring_low = yest_low <= ema8_yest
        aggro_pullback = twoday_high < threeday_high
        pullback = aggro_pullback if self.config.relaxed_entry_rules else False
        pullback_failure = (close > yest_high and yest_high < twoday_high) or pullback
        ema_setup = (
            ema8_yest > ema21_yest
            and ema8_yest1 > ema21_yest1
            and ema8_yest2 > ema21_yest2
        )
        return (
            monthly_bull
            and monthly_price
            and weekly_bull
            and weekly_price
            and daily_bull1
            and daily_bull2
            and daily_price
            and monthly_candle
            and weekly_candle
            and daily_candle
            and ring_low
            and pullback_failure
            and ema_setup
        )

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._take_profit = 0.0
        self._stop_loss = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.unsubscribe_bars(self.monthly_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._month_fast.reset()
        self._month_slow.reset()
        self._week_fast.reset()
        self._week_slow.reset()
        self._day_fast.reset()
        self._day_slow.reset()
        self._day_filter.reset()
        self._day_trend.reset()
        self._highs.clear()
        self._lows.clear()
        self._ema8_hist.clear()
        self._ema21_hist.clear()
        self._current_week_key = None
        self._current_month_key = None
        self._month_open = 0.0
        self._month_close = 0.0
        self._week_open = 0.0
        self._week_close = 0.0
        self._clear_bracket()
        self._exit_pending = False
