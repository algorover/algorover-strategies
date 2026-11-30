from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _DailyAtrSupertrend:
    """Pine custom SuperTrend from FMZ 3230 (not ``ta.supertrend``)."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up_trend = 0.0
        self.down_trend = 0.0
        self.trend = 1
        self.prev_close: float | None = None
        self._initialized = False

    def update(self, high: float, low: float, close: float, atr: float) -> float | None:
        up_lev = low - self.multiplier * atr
        dn_lev = high + self.multiplier * atr
        if not self._initialized:
            self.up_trend = up_lev
            self.down_trend = dn_lev
            self.trend = 1
            self.prev_close = close
            self._initialized = True
            return self.up_trend

        assert self.prev_close is not None
        prev_up = self.up_trend
        prev_down = self.down_trend
        prev_trend = self.trend
        self.up_trend = max(up_lev, prev_up) if self.prev_close > prev_up else up_lev
        self.down_trend = min(dn_lev, prev_down) if self.prev_close < prev_down else dn_lev
        if close > prev_down:
            self.trend = 1
        elif close < prev_up:
            self.trend = -1
        else:
            self.trend = prev_trend
        st_line = self.up_trend if self.trend == 1 else self.down_trend
        self.prev_close = close
        return st_line

    def reset(self) -> None:
        self.up_trend = 0.0
        self.down_trend = 0.0
        self.trend = 1
        self.prev_close = None
        self._initialized = False


class DailyAtrSupertrendCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_multiplier: PositiveFloat = 1.0
    st_period: PositiveInt = 50
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.65
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 90


class DailyAtrSupertrendCrossFlip(Strategy):
    """Daily close crossover of custom ATR SuperTrend line.

    FMZ index 3230 (Trend-Following-Strategy-Based-on-Moving-Average-and-Super-Trend.md).
    Executable entries use ``ta.crossover(close, st_line)`` / crossunder only; VHMA
    and daily security OHLC plots are display-only. Source ``period: 1d`` and
    ``request.security(..., D, ...)`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-14: trend flip uses current close vs prior bands (Pine ``c``).
    """

    def __init__(self, config: DailyAtrSupertrendCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.st_period), ma_type=MovingAverageType.WILDER)
        self._supertrend = _DailyAtrSupertrend(float(config.st_multiplier))
        self._prev_close: float | None = None
        self._prev_st_line: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        if self._holding_limit_reached():
            return
        if signals is None or self._has_pending():
            return

        buy, sell = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if buy:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif sell:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            return None
        st_line = self._supertrend.update(high, low, close, self._atr.value)
        if st_line is None or self._prev_close is None or self._prev_st_line is None:
            self._prev_close = close
            self._prev_st_line = st_line
            return None

        buy = crossed_over(self._prev_close, self._prev_st_line, close, st_line)
        sell = crossed_under(self._prev_close, self._prev_st_line, close, st_line)
        self._prev_close = close
        self._prev_st_line = st_line
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                strategy_slug="daily-atr-supertrend-cross-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-atr-supertrend-cross-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._atr.reset()
        self._supertrend.reset()
        self._prev_close = None
        self._prev_st_line = None
