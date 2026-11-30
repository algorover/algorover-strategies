from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "weekly-ema8-pattern-long"


@dataclass(frozen=True)
class DailyCandle:
    open: float
    high: float
    low: float
    close: float


class WeeklyEma8PatternLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    ema_length: PositiveInt = 8
    rare_signal: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 120


class WeeklyEma8PatternLong(Strategy):
    """Daily candle patterns filtered by weekly EMA8 support.

    FMZ index 3192 (Top-Trading-Only-Based-on-Weekly-EMA8-Strategy.md). Daily
    engulfing, hammer, or closing-price-reversal patterns with close above weekly
    EMA8 enter long; bearish counterparts below EMA8 exit. Weekly EMA uses
    ``ema(close[1], 8)`` via native ``1-WEEK-LAST-EXTERNAL`` bars. Rare-signal
    mode also requires open above/below EMA8. Long only. Chart ``period: 1d``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 1.0 maps to ``order_fraction`` 1.0 at leverage 1,
    envelope 1.0). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed daily low breaches the percentage from the actual average
    entry, then latches (cancel orders, keep closing) until flat with nothing pending; a
    long without a strategy position record is closed the same way.
    """

    def __init__(self, config: WeeklyEma8PatternLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.daily_bar_type = config.bar_type
        self.weekly_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.weekly_bar_spec}",
        )
        self._weekly_ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_weekly_close: float | None = None
        self._weekly_ema_value = 0.0
        self._prev_daily: DailyCandle | None = None
        self._prev_prev_low = 0.0
        self._prev_prev_high = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.daily_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.daily_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.weekly_bar_type:
            self._update_weekly(data.close.as_double())
        elif data.bar_type == self.daily_bar_type:
            self._remember_daily(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._update_weekly(bar.close.as_double())
            return
        if bar.bar_type != self.daily_bar_type:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                self._remember_daily(bar)
                return
            is_long = False
        if not self._weekly_ema.initialized or self._prev_daily is None:
            self._remember_daily(bar)
            return
        if self._has_pending():
            self._remember_daily(bar)
            return

        current = DailyCandle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        media8 = self._weekly_ema_value
        prev = self._prev_daily
        body = abs(current.close - current.open)

        bullish_engulf = (
            current.close > current.open
            and prev.close < prev.open
            and current.close >= prev.open
            and current.open <= prev.close
            and current.close > media8
        )
        bullish_hammer = (
            2.0 * body < (min(current.close, current.open) - current.low)
            and (current.high - max(current.close, current.open)) < body
            and current.close > current.open
            and current.close > media8
        )
        bullish_fr = (
            current.low < prev.low
            and current.low < self._prev_prev_low
            and current.close > prev.close
            and current.close > current.open
            and current.close > media8
        )
        buy = bullish_engulf or bullish_hammer or bullish_fr

        bearish_engulf = (
            current.close < current.open
            and prev.close > prev.open
            and current.close <= prev.open
            and current.open >= prev.close
            and current.close < media8
        )
        bearish_hammer = (
            2.0 * body < (current.high - max(current.close, current.open))
            and (min(current.close, current.open) - current.low) < body
            and current.close < current.open
            and current.close < media8
        )
        bearish_fr = (
            current.high > prev.high
            and current.high > self._prev_prev_high
            and current.close < prev.close
            and current.close < current.open
            and current.close < media8
        )
        sell = bearish_engulf or bearish_hammer or bearish_fr

        if self.config.rare_signal:
            buy = buy and current.open > media8
            sell = sell and current.open < media8

        if buy and not is_long:
            self._enter_long(current.close)
        elif sell and is_long:
            self._close_long()

        self._remember_daily(bar)

    def _update_weekly(self, close: float) -> None:
        if self._prev_weekly_close is not None:
            self._weekly_ema.update_raw(self._prev_weekly_close)
            if self._weekly_ema.initialized:
                self._weekly_ema_value = float(self._weekly_ema.value)
        self._prev_weekly_close = close

    def _remember_daily(self, bar: Bar) -> None:
        if self._prev_daily is not None:
            self._prev_prev_low = self._prev_daily.low
            self._prev_prev_high = self._prev_daily.high
        self._prev_daily = DailyCandle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _close_long(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.daily_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._weekly_ema.reset()
        self._prev_weekly_close = None
        self._weekly_ema_value = 0.0
        self._prev_daily = None
        self._prev_prev_low = 0.0
        self._prev_prev_high = 0.0
        self._exit_pending = False
