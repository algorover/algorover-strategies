from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class DailyEmaCrossRsiTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 20
    mid_length: PositiveInt = 30
    slow_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_midline: PositiveFloat = 50.0
    take_profit_pct: PositiveFloat = 0.50
    trailing_stop_pct: PositiveFloat = 0.25
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.3
    warmup_days: PositiveInt = 250


class DailyEmaCrossRsiTrailLong(Strategy):
    """Daily EMA20/30 cross long with EMA200 filter, RSI gate, and percent trail/TP.

    FMZ index 4215 (Multi-EMA-Trend-Following-Strategy-with-Dynamic-Stop-Loss.md).
    Long on ``crossover(ema20, ema30)`` with close above EMA200 and RSI above 50; exit at
    +50% take-profit or 25% trail from highest close since entry. Pine ``request.security``
    daily EMAs → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: DailyEmaCrossRsiTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.trailing_stop_pct < 1:
            raise ValueError("trailing_stop_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.fast_length))
        self._ema_mid = ExponentialMovingAverage(int(config.mid_length))
        self._ema_slow = ExponentialMovingAverage(int(config.slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_mid: float | None = None
        self._exit_pending = False
        self._entry_price = 0.0
        self._highest = 0.0
        self._take_profit = 0.0
        self._trail_stop = 0.0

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
        close = bar.close.as_double()
        entry_sig = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)

        if is_long and self._entry_price > 0.0:
            self._highest = max(self._highest, close)
            self._trail_stop = self._highest * (1.0 - float(self.config.trailing_stop_pct))
            if self._exit_pending or close >= self._take_profit or close <= self._trail_stop:
                self._exit_pending = True
                if not self._has_pending():
                    self.close_all_positions(trade_id, reduce_only=True)
                return

        if self._has_pending():
            return

        if not is_long:
            self._clear_levels()
            if entry_sig:
                self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_mid = self._prev_mid
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        if not all(x.initialized for x in (self._ema_fast, self._ema_mid, self._ema_slow, self._rsi)):
            return False
        fast = float(self._ema_fast.value)
        mid = float(self._ema_mid.value)
        slow = float(self._ema_slow.value)
        rsi = float(self._rsi.value) * 100.0
        self._prev_fast = fast
        self._prev_mid = mid
        if not trade or prev_fast is None or prev_mid is None:
            return False
        return (
            _crossed_over(prev_fast, prev_mid, fast, mid)
            and close > slow
            and rsi > float(self.config.rsi_midline)
        )

    def _clear_levels(self) -> None:
        self._exit_pending = False
        self._entry_price = 0.0
        self._highest = 0.0
        self._take_profit = 0.0
        self._trail_stop = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self._entry_price = price
            self._highest = price
            self._take_profit = price * (1.0 + float(self.config.take_profit_pct))
            self._trail_stop = price * (1.0 - float(self.config.trailing_stop_pct))
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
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
                strategy_slug="daily-ema-cross-rsi-trail-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-ema-cross-rsi-trail-long", instrument_id=str(self.config.instrument_id),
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
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._prev_fast = None
        self._prev_mid = None
        self._clear_levels()
