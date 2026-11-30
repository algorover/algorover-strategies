from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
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

STRATEGY_SLUG = "ema-stack-momentum-pullback-bracket-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _linreg_endpoint(values: deque[float]) -> float | None:
    if len(values) < 2:
        return None
    series = list(values)
    n = len(series)
    sum_x = sum(range(n))
    sum_y = sum(series)
    sum_xy = sum(i * y for i, y in enumerate(series))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0:
        return series[-1]
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * (n - 1)


class _KcMomentum:
    def __init__(self, length: int) -> None:
        self._length = length
        self._closes: deque[float] = deque(maxlen=length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._src_hist: deque[float] = deque(maxlen=length)

    def update(self, high: float, low: float, close: float) -> float | None:
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._closes) < self._length:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        sma_close = sum(self._closes) / len(self._closes)
        average_kc = (highest + lowest) / 2.0
        src = close - (average_kc + sma_close) / 2.0
        self._src_hist.append(src)
        if len(self._src_hist) < self._length:
            return None
        return _linreg_endpoint(self._src_hist)

    def reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._src_hist.clear()


class EmaStackMomentumPullbackBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    ema_20_length: PositiveInt = 20
    ema_50_length: PositiveInt = 50
    ema_100_length: PositiveInt = 100
    ema_200_length: PositiveInt = 200
    kc_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    stop_loss_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 3.0
    pullback_range_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStackMomentumPullbackBracketLong(Strategy):
    """Four-EMA stack with dual momentum and pullback entry plus ATR brackets.

    FMZ index 3777 (Multi-Timeframe-EMA-Trend-Momentum-Trading-Strategy.md). Long when
    EMA(20/50/100/200) stack aligns, daily and weekly linreg momentum rise, and price sits
    within ``pullback_range_pct`` of EMA(20). Entry-fixed ATR stop/take-profit. Weekly
    ``request.security`` → native ``1-WEEK-LAST-EXTERNAL``. Source ``period: 1h``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The ATR stop fixed at entry is the loss exit; a bracket
    breach closes reduce-only and latches (cancel open orders, keep closing) until actually
    flat with nothing pending. A position found without bracket state (restart) gets its
    brackets rebuilt from ``avg_px_open`` and the current ATR; if that is impossible it is
    closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    bracket rebuild.
    """

    def __init__(self, config: EmaStackMomentumPullbackBracketLongConfig) -> None:
        super().__init__(config)
        lengths = (
            config.ema_20_length,
            config.ema_50_length,
            config.ema_100_length,
            config.ema_200_length,
        )
        if not all(lengths[i] < lengths[i + 1] for i in range(len(lengths) - 1)):
            raise ValueError("EMA lengths must be strictly increasing")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_atr_mult < 0.1:
            raise ValueError("stop_loss_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.weekly_bar_type = _derive_bar_type(config.instrument_id, config.weekly_bar_spec)
        self._ema20 = ExponentialMovingAverage(int(config.ema_20_length))
        self._ema50 = ExponentialMovingAverage(int(config.ema_50_length))
        self._ema100 = ExponentialMovingAverage(int(config.ema_100_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_200_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._daily_mom = _KcMomentum(int(config.kc_length))
        self._weekly_mom = _KcMomentum(int(config.kc_length))
        self._prev_daily_mom: float | None = None
        self._current_daily_mom: float | None = None
        self._prev_weekly_mom: float | None = None
        self._weekly_mom_value: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.weekly_bar_type:
                self._advance_weekly(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.weekly_bar_type:
            self._advance_weekly(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self._exit_pending and not self._bracket_ready():
            # Restart or lost state: rebuild from the actual average entry and current ATR.
            self._rebuild_brackets()
        exit_now = is_long and (not self._bracket_ready() or self._bracket_hit(high=high, low=low))

        long_sig = self._advance_signal(bar, trade=True)
        if self._exit_pending or exit_now:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long or self._has_pending() or not long_sig or not self._is_flat():
            return

        close = bar.close.as_double()
        if self._enter(close):
            self._set_brackets(entry=close, atr=float(self._atr.value))

    def _set_brackets(self, *, entry: float, atr: float) -> None:
        self._stop_price = entry - float(self.config.stop_loss_atr_mult) * atr
        self._take_profit_price = entry + float(self.config.take_profit_atr_mult) * atr

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _bracket_ready(self) -> bool:
        return self._stop_price > 0.0 and self._take_profit_price > 0.0

    def _rebuild_brackets(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not self._atr.initialized:
            return
        entry = float(positions[0].avg_px_open)
        if entry > 0.0:
            self._set_brackets(entry=entry, atr=float(self._atr.value))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_weekly(self, bar: Bar) -> None:
        mom = self._weekly_mom.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if mom is not None:
            self._prev_weekly_mom = self._weekly_mom_value
            self._weekly_mom_value = mom

    def _advance_signal(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        self._ema20.update_raw(close)
        self._ema50.update_raw(close)
        self._ema100.update_raw(close)
        self._ema200.update_raw(close)
        self._atr.handle_bar(bar)
        daily_mom = self._daily_mom.update(high, low, close)

        if daily_mom is not None:
            self._prev_daily_mom = self._current_daily_mom
            self._current_daily_mom = daily_mom

        if not trade:
            return False
        if (
            not self._ema20.initialized
            or not self._ema50.initialized
            or not self._ema100.initialized
            or not self._ema200.initialized
            or not self._atr.initialized
            or daily_mom is None
            or self._weekly_mom_value is None
            or self._prev_daily_mom is None
            or self._prev_weekly_mom is None
        ):
            return False

        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)
        ema100 = float(self._ema100.value)
        ema200 = float(self._ema200.value)
        ema_aligned = ema20 > ema50 > ema100 > ema200
        daily_increasing = daily_mom > 0.0 and daily_mom > self._prev_daily_mom
        weekly_increasing = self._weekly_mom_value > 0.0 and self._weekly_mom_value > self._prev_weekly_mom
        pct = float(self.config.pullback_range_pct) / 100.0
        upper = ema20 * (1.0 + pct)
        lower = ema20 * (1.0 - pct)
        pullback = lower <= close <= upper
        return ema_aligned and daily_increasing and weekly_increasing and pullback

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._ema20.reset()
        self._ema50.reset()
        self._ema100.reset()
        self._ema200.reset()
        self._atr.reset()
        self._daily_mom.reset()
        self._weekly_mom.reset()
        self._prev_daily_mom = None
        self._prev_weekly_mom = None
        self._weekly_mom_value = None
        self._current_daily_mom = None
        self._clear_brackets()
        self._exit_pending = False
