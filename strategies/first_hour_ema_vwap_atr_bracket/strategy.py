from __future__ import annotations

from collections import deque
from datetime import date, datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)

STRATEGY_SLUG = "first-hour-ema-vwap-atr-bracket"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FirstHourEmaVwapAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    session_start_hour: int = 9
    session_start_minute: int = 15
    first_candle_minutes: PositiveInt = 60
    ema_period: PositiveInt = 9
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.0
    target_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FirstHourEmaVwapAtrBracket(Strategy):
    """First-hour high/low breakout with EMA/VWAP slope and ATR bracket exits.

    FMZ index 5567 (Quantitative-Breakout-Strategy-First-Hour-ATR-Stop-Loss-with-EMA-Slope-Optimization.md).
    Long after the first session hour when close breaks the recorded high, EMA9 crosses
    above session VWAP, and EMA slope is positive; short mirror. Brackets use ATR stop
    and fixed percent target.     Pine session defaults 9:15 are configurable for venue
    timezone. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-21: session VWAP now accumulates all session bars (not
    first-hour only); ATR stop refreshes from position avg each bar like Pine.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The ATR stop (anchored to the actual average entry price)
    and percent target cancel open orders and close reduce-only through a persistent
    latch until the account is actually flat with nothing pending; a net position without
    a strategy position record is closed through the same latch. After a restart the
    bracket is rebuilt from the cached position ``avg_px_open``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (notional_fraction 0.3 →
    order_fraction 0.3 at leverage 1) and exit latch.
    """

    def __init__(self, config: FirstHourEmaVwapAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._first_hour_high: float | None = None
        self._first_hour_low: float | None = None
        self._first_hour_complete = False
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._vwap: float | None = None
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._atr = AverageTrueRange(int(config.atr_period))
        self._prev_close: float | None = None
        self._prev_first_high: float | None = None
        self._prev_first_low: float | None = None
        self._prev_ema: float | None = None
        self._prev_vwap: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        bar_date = bar_time.date()
        if self._session_date is not None and bar_date != self._session_date:
            self._reset_session()
        self._session_date = bar_date

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        typical = (high + low + close) / 3.0
        volume = bar.volume.as_double()

        session_start = bar_time.replace(
            hour=int(self.config.session_start_hour),
            minute=int(self.config.session_start_minute),
            second=0,
            microsecond=0,
        )
        session_end = session_start + timedelta(minutes=int(self.config.first_candle_minutes))

        if session_start <= bar_time:
            self._cum_pv += typical * volume
            self._cum_vol += volume
            if self._cum_vol > 0.0:
                self._vwap = self._cum_pv / self._cum_vol

        if session_start <= bar_time <= session_end:
            self._first_hour_high = high if self._first_hour_high is None else max(self._first_hour_high, high)
            self._first_hour_low = low if self._first_hour_low is None else min(self._first_hour_low, low)
        elif bar_time > session_end:
            self._first_hour_complete = True

        self._ema.update_raw(close)
        self._atr.update_raw(high, low, close)

        prev_close = self._prev_close
        prev_first_high = self._prev_first_high
        prev_first_low = self._prev_first_low
        prev_ema = self._prev_ema
        prev_vwap = self._prev_vwap

        is_long = False
        is_short = False
        if trade:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)

        blocked = False
        if trade and (is_long or is_short or self._exit_pending):
            exit_now = self._exit_pending
            pos = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if (is_long or is_short) and not exit_now and not pos:
                # Net position without a strategy position record: exit rather than hold.
                exit_now = True
            elif (is_long or is_short) and not exit_now:
                atr = float(self._atr.value) if self._atr.initialized else 0.0
                mult = float(self.config.atr_multiplier)
                tp_ratio = float(self.config.target_pct) / 100.0
                entry_px = float(pos[0].avg_px_open)
                if is_long:
                    self._stop_price = entry_px - atr * mult
                    self._take_profit_price = entry_px * (1.0 + tp_ratio)
                    exit_now = low <= self._stop_price or high >= self._take_profit_price
                else:
                    self._stop_price = entry_px + atr * mult
                    self._take_profit_price = entry_px * (1.0 - tp_ratio)
                    exit_now = high >= self._stop_price or low <= self._take_profit_price
            if exit_now:
                self._clear_brackets()
                blocked = self._latch_exit(is_long or is_short)
                is_long = is_short = False

        long_condition = False
        short_condition = False
        if (
            trade
            and self._first_hour_complete
            and self._first_hour_high is not None
            and self._first_hour_low is not None
            and self._vwap is not None
            and self._ema.initialized
            and prev_close is not None
            and prev_first_high is not None
            and prev_first_low is not None
            and prev_ema is not None
            and prev_vwap is not None
        ):
            ema = float(self._ema.value)
            ema_slope = ema - prev_ema
            long_breakout = crossed_over(prev_close, prev_first_high, close, self._first_hour_high)
            long_confirm = crossed_over(prev_ema, prev_vwap, ema, self._vwap) and ema_slope > 0.0
            short_breakout = crossed_under(prev_close, prev_first_low, close, self._first_hour_low)
            short_confirm = crossed_under(prev_ema, prev_vwap, ema, self._vwap) and ema_slope < 0.0
            long_condition = long_breakout and long_confirm
            short_condition = short_breakout and short_confirm

        if trade and not blocked and not self._has_pending() and not is_long and not is_short:
            atr = float(self._atr.value) if self._atr.initialized else 0.0
            mult = float(self.config.atr_multiplier)
            tp_ratio = float(self.config.target_pct) / 100.0
            if long_condition:
                self._enter(OrderSide.BUY, close)
                self._stop_price = close - atr * mult
                self._take_profit_price = close * (1.0 + tp_ratio)
            elif short_condition:
                self._enter(OrderSide.SELL, close)
                self._stop_price = close + atr * mult
                self._take_profit_price = close * (1.0 - tp_ratio)

        self._prev_close = close
        self._prev_first_high = self._first_hour_high
        self._prev_first_low = self._first_hour_low
        if self._ema.initialized:
            self._prev_ema = float(self._ema.value)
        if self._vwap is not None:
            self._prev_vwap = self._vwap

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

    def _reset_session(self) -> None:
        self._first_hour_high = None
        self._first_hour_low = None
        self._first_hour_complete = False
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._vwap = None
        self._prev_first_high = None
        self._prev_first_low = None
        self._prev_vwap = None
        self._clear_brackets()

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
        if quantity is not None:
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
        self._session_date = None
        self._exit_pending = False
        self._reset_session()
        self._ema.reset()
        self._atr.reset()
        self._prev_close = None
        self._prev_ema = None
