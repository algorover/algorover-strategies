from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DailyRangeBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 20
    take_profit_pct: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.32
    warmup_days: PositiveInt = 30


class DailyRangeBreakoutBracket(Strategy):
    """Daily high/low range breakout with percent brackets.

    FMZ index 3029 (基于价格行动的黄金交易算法Gold-Price-Action-Trading-Algorithm.md).
    Long when high and close exceed prior ``highest(high, lookback)``; short when low
    and close break below prior extremes. Pine fixed 500/200 XAU points become
    ``take_profit_pct`` / ``stop_loss_pct`` (2.5% / 1.0% preserving 2.5:1 ratio).
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Gold XAUUSD → crypto perp.
    ``order_fraction`` replaces Pine default sizing.
    """

    def __init__(self, config: DailyRangeBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not all(0.001 <= x < 100 for x in (config.stop_loss_pct, config.take_profit_pct)):
            raise ValueError("bracket percentages must be at least 0.001 and below 100")
        self._exit_pending = False
        lb = int(config.lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._prev_highest: float | None = None
        self._prev_lowest: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._stash_window(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        prev_highest = self._prev_highest
        prev_lowest = self._prev_lowest
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._stash_window(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            stop_hit = low <= self._stop_price if is_long else high >= self._stop_price
            tp_hit = high >= self._take_profit_price if is_long else low <= self._take_profit_price
            if self._exit_pending or stop_hit or tp_hit or min(self._stop_price, self._take_profit_price) <= 0:
                self._exit_pending = True
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if self._has_pending():
            return
        long_cond = (
            prev_highest is not None
            and prev_lowest is not None
            and high > prev_highest
            and close > prev_highest
        )
        short_cond = (
            prev_highest is not None
            and prev_lowest is not None
            and low < prev_highest
            and close < prev_lowest
        )

        if is_long or is_short:
            if (is_long and short_cond) or (is_short and long_cond):
                self._exit_pending = True
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._exit_pending = False
        self._clear_brackets()
        if long_cond:
            self._enter(OrderSide.BUY, close)
        elif short_cond:
            self._enter(OrderSide.SELL, close)

    def _stash_window(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        lb = int(self.config.lookback)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) >= lb:
            self._prev_highest = max(self._highs)
            self._prev_lowest = min(self._lows)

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
            direction = 1 if side == OrderSide.BUY else -1
            self._stop_price = price * (1.0 - direction * float(self.config.stop_loss_pct) / 100.0)
            self._take_profit_price = price * (1.0 + direction * float(self.config.take_profit_pct) / 100.0)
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
                strategy_slug="daily-range-breakout-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-range-breakout-bracket", instrument_id=str(self.config.instrument_id),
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
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._prev_highest = None
        self._prev_lowest = None
        self._clear_brackets()
