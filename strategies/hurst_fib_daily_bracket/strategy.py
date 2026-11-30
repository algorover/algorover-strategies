from __future__ import annotations

import math
from collections import deque
from datetime import date, datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _Hurst:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=length)
        self._cum_devs: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < self.length:
            return None
        closes = list(self._closes)
        mean = sum(closes) / self.length
        cum_dev = sum(c - mean for c in closes)
        self._cum_devs.append(cum_dev)
        if len(self._cum_devs) < self.length:
            return None
        r_range = max(self._cum_devs) - min(self._cum_devs)
        variance = sum((c - mean) ** 2 for c in closes) / self.length
        stdev = math.sqrt(variance)
        if stdev == 0.0:
            self.value = None
            return None
        self.value = math.log(r_range / stdev) / math.log(self.length)
        return self.value

    def reset(self) -> None:
        self._closes.clear()
        self._cum_devs.clear()
        self.value = None


STRATEGY_SLUG = "hurst-fib-daily-bracket"


class HurstFibDailyBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    hurst_length: PositiveInt = 50
    risk_pct: PositiveFloat = 2.0
    rr_ratio: PositiveFloat = 2.0
    max_trades_per_day: PositiveInt = 5
    max_total_trades: PositiveInt = 510
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HurstFibDailyBracket(Strategy):
    """Daily Hurst filter with Fibonacci retracement cross entries and brackets.

    FMZ index 3274 (Multi-Timeframe-Hurst-Exponent-and-Fibonacci-Retracement-Dynamic-Trend-Trading-Strategy.md).
    Long on ``crossover(close, fib_618)`` when daily Hurst > 0.5; short on
    ``crossunder(close, fib_382)`` when daily Hurst < 0.5. Brackets refresh from
    average entry at 2% stop and 1:2 reward. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL`` with native ``1-DAY`` fib/Hurst feed.

    Managed runtime: openings go only through the shared capital-fraction decision
    with the Runtime exposure snapshot. An opposite signal closes the open position
    reduce-only first and opens the new side in ``on_position_closed`` only once
    actually flat with no pending orders. A bracket hit cancels open orders and
    latches reduce-only closing until flat with nothing pending (no entry on that
    path). Brackets are rebuilt from ``avg_px_open`` every bar, so a restarted
    position keeps its stop; a net position without a strategy position record is
    closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal and bracket exit latch.
    """

    def __init__(self, config: HurstFibDailyBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.risk_pct < 100:
            raise ValueError("risk_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self._hurst_hourly = _Hurst(int(config.hurst_length))
        self._hurst_daily = _Hurst(int(config.hurst_length))
        self._daily_high: float | None = None
        self._daily_low: float | None = None
        self._daily_hurst: float | None = None
        self._prev_close: float | None = None
        self._prev_fib_618 = 0.0
        self._prev_fib_382 = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trades_today = 0
        self._global_trades = 0
        self._trade_day: date | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._advance_daily(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_hourly(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._advance_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        exit_now = False
        if is_long or is_short:
            if self._entry_price() is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                exit_now = True
            else:
                self._refresh_brackets(long=is_long)
                exit_now = self._bracket_hit(long=is_long, high=high, low=low)
        long_sig, short_sig = self._advance_hourly(bar, trade=True)
        if self._exit_pending or exit_now:
            self._clear_brackets()
            self._latch_exit(is_long or is_short)
            return

        if self._has_pending() or (not long_sig and not short_sig):
            return
        if not self._can_trade(bar):
            return

        if long_sig and self.config.allow_long and not is_long:
            self._enter_or_defer(OrderSide.BUY, close, in_position=is_short)
            self._register_trade(bar)
        elif short_sig and self.config.allow_short and not is_short:
            self._enter_or_defer(OrderSide.SELL, close, in_position=is_long)
            self._register_trade(bar)

    def _enter_or_defer(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _advance_daily(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._daily_high = high
        self._daily_low = low
        self._hurst_daily.update(close)
        if self._hurst_daily.value is not None:
            self._daily_hurst = self._hurst_daily.value

    def _fib_levels(self) -> tuple[float, float] | None:
        if self._daily_high is None or self._daily_low is None:
            return None
        span = self._daily_high - self._daily_low
        fib_382 = self._daily_low + 0.382 * span
        fib_618 = self._daily_low + 0.618 * span
        return fib_382, fib_618

    def _advance_hourly(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._hurst_hourly.update(close)
        levels = self._fib_levels()
        long_sig = short_sig = False
        if levels is not None and self._daily_hurst is not None and self._prev_close is not None:
            fib_382, fib_618 = levels
            if trade:
                if (
                    self._prev_close <= self._prev_fib_618
                    and close > fib_618
                    and self._daily_hurst > 0.5
                ):
                    long_sig = True
                if (
                    self._prev_close >= self._prev_fib_382
                    and close < fib_382
                    and self._daily_hurst < 0.5
                ):
                    short_sig = True
            self._prev_fib_382 = fib_382
            self._prev_fib_618 = fib_618
        self._prev_close = close
        return long_sig, short_sig

    def _bar_day(self, bar: Bar):
        return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()

    def _can_trade(self, bar: Bar) -> bool:
        bar_day = self._bar_day(bar)
        if self._trade_day != bar_day:
            self._trade_day = bar_day
            self._trades_today = 0
        return (
            self._trades_today < int(self.config.max_trades_per_day)
            and self._global_trades < int(self.config.max_total_trades)
        )

    def _register_trade(self, bar: Bar) -> None:
        bar_day = self._bar_day(bar)
        if self._trade_day != bar_day:
            self._trade_day = bar_day
            self._trades_today = 0
        self._trades_today += 1
        self._global_trades += 1

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _refresh_brackets(self, *, long: bool) -> None:
        entry = self._entry_price()
        if entry is None:
            return
        risk = float(self.config.risk_pct) / 100.0
        reward = float(self.config.rr_ratio) * risk
        if long:
            self._stop_price = entry * (1.0 - risk)
            self._take_profit_price = entry * (1.0 + reward)
        else:
            self._stop_price = entry * (1.0 + risk)
            self._take_profit_price = entry * (1.0 - reward)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._hurst_hourly.reset()
        self._hurst_daily.reset()
        self._daily_high = None
        self._daily_low = None
        self._daily_hurst = None
        self._prev_close = None
        self._prev_fib_618 = 0.0
        self._prev_fib_382 = 0.0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
        self._trades_today = 0
        self._global_trades = 0
        self._trade_day = None
