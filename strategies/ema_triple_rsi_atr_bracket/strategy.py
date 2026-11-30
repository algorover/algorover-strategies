from __future__ import annotations

from collections import deque
from datetime import date, datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-triple-rsi-atr-bracket"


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


class EmaTripleRsiAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 9
    long_ema_length: PositiveInt = 20
    ref_ema_length: PositiveInt = 50
    rsi_period: PositiveInt = 14
    rsi_buy_low: PositiveFloat = 45.0
    rsi_buy_high: PositiveFloat = 70.0
    rsi_sell_low: PositiveFloat = 30.0
    rsi_sell_high: PositiveFloat = 55.0
    atr_period: PositiveInt = 14
    trend_atr_mult: PositiveFloat = 1.1
    atr_stop_mult: PositiveFloat = 2.5
    atr_tp_mult: PositiveFloat = 3.5
    ema_slope_len: PositiveInt = 5
    ema_slope_buy_floor: float = -0.2
    ema_slope_sell_ceiling: float = 0.2
    max_trades_per_day: PositiveInt = 1
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaTripleRsiAtrBracket(Strategy):
    """EMA(9/20/50) cross with RSI, ATR distance filter and ATR brackets.

    FMZ index 3266 (Multi-EMA-Trend-Following-with-Dynamic-ATR-Based-Exit-Strategy-for-Cryptocurrency-Trading.md).
    Pine: ``ta.crossover(shortEMA, longEMA)`` with RSI band, price vs EMA(50) distance
    ``> 1.1*ATR``, linreg EMA(50) slope filter, one trade per day, and ``strategy.exit``
    at ``close ± atrSL/atrTP`` (default 2.5/3.5 ATR). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine risk-based qty.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The ATR brackets are fixed from the entry signal
    close and the ATR at entry; after a restart without bracket state they are rebuilt
    from the actual average fill and the current ATR, or the position is closed when
    no ATR is available.
    Exits latch (cancel open orders, keep closing reduce-only) until actually flat
    with nothing pending; no entry is taken on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: EmaTripleRsiAtrBracketConfig) -> None:
        super().__init__(config)
        if config.short_ema_length >= config.long_ema_length:
            raise ValueError("short_ema_length must be less than long_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_stop_mult < 0.1 or config.atr_tp_mult < 0.1:
            raise ValueError("atr_stop_mult and atr_tp_mult must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short = ExponentialMovingAverage(int(config.short_ema_length))
        self._long = ExponentialMovingAverage(int(config.long_ema_length))
        self._ref = ExponentialMovingAverage(int(config.ref_ema_length))
        self.rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self.atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._ref_hist: deque[float] = deque(maxlen=int(config.ema_slope_len))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._daily_trades = 0
        self._trade_day: date | None = None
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
            self._advance(data, manage=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._roll_trade_day(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = not self._rebuild_brackets_if_missing(is_long, is_short)
        bracket_hit = (
            in_position and not unprotected and self._bracket_hit(long=is_long, high=high, low=low)
        )

        buy_sig, sell_sig = self._advance(bar, manage=True)
        if self._exit_pending or unprotected or bracket_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not buy_sig and not sell_sig):
            return
        if self._daily_trades >= int(self.config.max_trades_per_day):
            return

        close = bar.close.as_double()
        if buy_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
            self._daily_trades += 1
        elif sell_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)
            self._daily_trades += 1

    def _advance(self, bar: Bar, *, manage: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._short.update_raw(close)
        self._long.update_raw(close)
        self._ref.update_raw(close)
        self.rsi.update_raw(close)
        self.atr.update_raw(high, low, close)

        buy_sig = sell_sig = False
        if (
            manage
            and self._short.initialized
            and self._long.initialized
            and self._ref.initialized
            and self.rsi.initialized
            and self.atr.initialized
            and prev_short is not None
            and prev_long is not None
        ):
            short_val = float(self._short.value)
            long_val = float(self._long.value)
            ref_val = float(self._ref.value)
            rsi_val = float(self.rsi.value)
            atr_val = float(self.atr.value)
            self._ref_hist.append(ref_val)
            slope = _linreg_endpoint(self._ref_hist)
            trending = abs(close - ref_val) > float(self.config.trend_atr_mult) * atr_val
            if slope is not None:
                buy_sig = (
                    prev_short <= prev_long
                    and short_val > long_val
                    and float(self.config.rsi_buy_low) < rsi_val < float(self.config.rsi_buy_high)
                    and close > ref_val
                    and close > long_val
                    and trending
                    and slope > float(self.config.ema_slope_buy_floor)
                )
                sell_sig = (
                    prev_short >= prev_long
                    and short_val < long_val
                    and float(self.config.rsi_sell_low) < rsi_val < float(self.config.rsi_sell_high)
                    and close < ref_val
                    and close < long_val
                    and trending
                    and slope < float(self.config.ema_slope_sell_ceiling)
                )
            self._prev_short = short_val
            self._prev_long = long_val
        elif self._short.initialized and self._long.initialized:
            self._prev_short = float(self._short.value)
            self._prev_long = float(self._long.value)
            if self._ref.initialized:
                self._ref_hist.append(float(self._ref.value))
        return buy_sig, sell_sig

    def _open(self, side: OrderSide, price: float) -> None:
        """Open one position; fix the ATR brackets from the signal close only on submit."""
        if self._enter(side, price):
            atr_val = float(self.atr.value) if self.atr.initialized else 0.0
            self._set_brackets(close=price, long=side == OrderSide.BUY, atr_val=atr_val)

    def _rebuild_brackets_if_missing(self, is_long: bool, is_short: bool) -> bool:
        """Rebuild missing brackets (e.g. after restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the
        caller fails closed through the exit latch.
        """
        if not (is_long or is_short) or self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        average = max((float(p.avg_px_open) for p in positions), default=0.0)
        if average <= 0.0 or not self.atr.initialized or float(self.atr.value) <= 0.0:
            return False
        self._set_brackets(close=average, long=is_long, atr_val=float(self.atr.value))
        return True

    def _set_brackets(self, *, close: float, long: bool, atr_val: float) -> None:
        sl = float(self.config.atr_stop_mult) * atr_val
        tp = float(self.config.atr_tp_mult) * atr_val
        if long:
            self._stop_price = close - sl
            self._take_profit_price = close + tp
        else:
            self._stop_price = close + sl
            self._take_profit_price = close - tp

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        # The closed position's brackets never carry over to the next position.
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _roll_trade_day(self, bar: Bar) -> None:
        bar_day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
        if self._trade_day != bar_day:
            self._trade_day = bar_day
            self._daily_trades = 0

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
        self._short.reset()
        self._long.reset()
        self._ref.reset()
        self.rsi.reset()
        self.atr.reset()
        self._ref_hist.clear()
        self._prev_short = None
        self._prev_long = None
        self._clear_brackets()
        self._daily_trades = 0
        self._trade_day = None
        self._exit_pending = False
        self._deferred_entry = None
