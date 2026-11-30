from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.period:
                return
            self.value = sum(self._pending) / self.period
            return
        self.value = ((self.period - 1) * self.value + tr) / self.period


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema200-momentum-threshold-bracket"


class Ema200MomentumThresholdBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_length: PositiveInt = 7
    momentum_long_threshold: float = 5.0
    momentum_short_threshold: float = -5.0
    use_ema_filter: bool = True
    ema_length: PositiveInt = 133
    use_atr_sl: bool = False
    atr_length: PositiveInt = 9
    atr_multiplier: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_ratio: PositiveFloat = 2.0
    max_daily_trades: PositiveInt = 2
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema200MomentumThresholdBracket(Strategy):
    """EMA-filtered momentum crossover with percent or ATR brackets when flat.

    FMZ index 5739 (Advanced-EMA-Momentum-Trend-Trading-Strategy.md). Long on
    ``crossover(mom, 5)`` with optional ``close > ema(200)``; short on
    ``crossunder(mom, -5)`` with ``close < ema(200)``. Entries only when flat;
    bracket stop/take-profit from entry. Source ``period: 2d`` (Binance no 2d)
    → ``3-DAY-LAST-EXTERNAL``; bar lengths rescaled ×2/3 (10→7, 200→133, 14→9).

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot; entries remain flat-only. A bracket stop or
    take-profit hit cancels open orders and closes reduce-only, latching until flat
    with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and bracket exit latch.
    """

    def __init__(self, config: Ema200MomentumThresholdBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._closes: deque[float] = deque(maxlen=int(config.momentum_length) + 1)
        self._prev_mom = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._daily_trade_count = 0
        self._trade_day: int | None = None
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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if (is_long or is_short) and (
            self._exit_pending or self._bracket_hit(high=high, low=low, long=is_long)
        ):
            # Bracket stop/limit hit: cancel, close reduce-only and latch until flat.
            self._advance(bar, trade=False)
            self._latch_exit(True)
            return

        if is_long or is_short:
            self._advance(bar, trade=False)
            return

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending and self._latch_exit(False):
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        stop_dist = self._stop_distance(high, low, close)
        tp_dist = stop_dist * float(self.config.take_profit_ratio)
        if long_sig:
            self._stop_price = close - stop_dist
            self._take_profit_price = close + tp_dist
            self._enter(OrderSide.BUY, close)
            self._daily_trade_count += 1
        elif short_sig:
            self._stop_price = close + stop_dist
            self._take_profit_price = close - tp_dist
            self._enter(OrderSide.SELL, close)
            self._daily_trade_count += 1

    def _stop_distance(self, high: float, low: float, close: float) -> float:
        if self.config.use_atr_sl and self._atr.initialized:
            return float(self._atr.value or 0.0) * float(self.config.atr_multiplier)
        return close * float(self.config.stop_loss_pct) / 100.0

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _day_key(self, bar: Bar) -> int:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return dt.year * 10000 + dt.month * 100 + dt.day

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        day_key = self._day_key(bar)
        if self._trade_day != day_key:
            self._trade_day = day_key
            self._daily_trade_count = 0

        self._closes.append(close)
        self._ema.update_raw(close)
        self._atr.update(high, low, close)

        mom = 0.0
        if len(self._closes) > int(self.config.momentum_length):
            mom = close - self._closes[0]

        prev_mom = self._prev_mom
        self._prev_mom = mom

        long_cross = crossed_over(
            prev_mom,
            float(self.config.momentum_long_threshold),
            mom,
            float(self.config.momentum_long_threshold),
        )
        short_cross = crossed_under(
            prev_mom,
            float(self.config.momentum_short_threshold),
            mom,
            float(self.config.momentum_short_threshold),
        )
        ema_ok_long = not self.config.use_ema_filter or (
            self._ema.initialized and close > float(self._ema.value)
        )
        ema_ok_short = not self.config.use_ema_filter or (
            self._ema.initialized and close < float(self._ema.value)
        )
        under_limit = self._daily_trade_count < int(self.config.max_daily_trades)
        ready = len(self._closes) > int(self.config.momentum_length) and self._ema.initialized

        long_sig = trade and ready and long_cross and ema_ok_long and under_limit
        short_sig = trade and ready and short_cross and ema_ok_short and under_limit
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema.reset()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._prev_mom = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._daily_trade_count = 0
        self._trade_day = None
        self._exit_pending = False
        self._deferred_entry = None
