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


class _DarvasBoxState:
    def __init__(self, box_length: int) -> None:
        if box_length < 3:
            raise ValueError("box_length must be at least 3")
        self.box_length = box_length
        self._highs: deque[float] = deque(maxlen=box_length + 1)
        self._lows: deque[float] = deque(maxlen=box_length)
        self._last_new_high: float | None = None
        self._bars_since_new_high: int | None = None
        self.top: float | None = None
        self.bottom: float | None = None
        self._previous_close: float | None = None
        self._previous_top: float | None = None

    def update(self, high: float, low: float, close: float) -> bool:
        prior_highs = list(self._highs)[-self.box_length :]
        new_high = bool(prior_highs) and high > max(prior_highs)
        self._highs.append(high)
        self._lows.append(low)
        if new_high:
            self._last_new_high = high
            self._bars_since_new_high = 0
        elif self._bars_since_new_high is not None:
            self._bars_since_new_high += 1

        highs = list(self._highs)
        k2_window = highs[-(self.box_length - 1) :]
        k3_window = highs[-(self.box_length - 2) :]
        box_confirmed = (
            self._bars_since_new_high == self.box_length - 2
            and len(k2_window) == self.box_length - 1
            and len(k3_window) == self.box_length - 2
            and max(k3_window) < max(k2_window)
            and self._last_new_high is not None
            and len(self._lows) == self.box_length
        )
        if box_confirmed:
            self.top = self._last_new_high
            self.bottom = min(self._lows)

        crossed = (
            self.top is not None
            and self._previous_top is not None
            and self._previous_close is not None
            and close > self.top
            and self._previous_close <= self._previous_top
        )
        self._previous_close = close
        self._previous_top = self.top
        return crossed


class DarvasBoxBreakoutRr5LongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    box_length: PositiveInt = 5
    reward_risk_multiple: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 30


class DarvasBoxBreakoutRr5Long(Strategy):
    """Darvas box top breakout long with box-bottom stop and 5R take profit.

    FMZ index 4906 (Bull-Market-Breakout-Darvas-Box-Buy-Strategy.md). Long on
    ``crossover(close, TopBox)``; stop at ``BottomBox``; take profit at entry plus
    five times the entry-to-stop distance (Pine ``stopLoss * 5`` absolute-price bug
    converted to risk-reward). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: DarvasBoxBreakoutRr5LongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = _DarvasBoxState(int(config.box_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        enter = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and (self._exit_pending or self._stop_price <= 0.0
                        or self._bracket_hit(high=bar.high.as_double(), low=bar.low.as_double())):
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long or self._has_pending():
            return
        self._exit_pending = False
        self._clear_brackets()
        if enter:
            close = bar.close.as_double()
            bottom = self._state.bottom
            if bottom is None or not 0.0 < bottom < close:
                return
            self._enter(close, bottom)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        crossed = self._state.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        return crossed if trade else False

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        if low <= self._stop_price:
            return True
        return self._take_profit_price > 0.0 and high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float, bottom: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price = bottom
        self._take_profit_price = price + float(self.config.reward_risk_multiple) * (price - bottom)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
                strategy_slug="darvas-box-breakout-rr5-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="darvas-box-breakout-rr5-long", instrument_id=str(self.config.instrument_id),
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
        self._state = _DarvasBoxState(int(self.config.box_length))
        self._clear_brackets()
