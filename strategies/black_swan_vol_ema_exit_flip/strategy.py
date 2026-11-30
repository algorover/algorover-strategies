from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BlackSwanVolEmaExitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 108
    slow_ema_length: PositiveInt = 127
    volatility_threshold: PositiveFloat = 0.0191
    max_pyramid_legs: PositiveInt = 3
    warmup_days: PositiveInt = 90
    max_total_exposure_fraction: PositiveFloat = 0.90


class BlackSwanVolEmaExitFlip(Strategy):
    """Black-swan bar volatility entries with EMA cross exits and pyramiding cap.

    FMZ index 5806 (黑天鹅波动与均线交叉动量跟踪策略-Black-Swan-Volatility-and-Moving-Average-Crossover-Momentum-Tracking-Strategy.md).
    Short when ``abs(close-open)/close > threshold`` on red bar; long on green bar;
    close shorts on EMA fast/slow crossover, close longs on crossunder. Pine
    ``pyramiding=3`` enforced via leg counters. SMA60/SMA20 plots omitted.
    Source ``period: 45m`` (Binance unsupported) → ``1-HOUR-LAST-EXTERNAL``;
    EMA lengths rescaled 45m→1h (×45/60): 144→108, 169→127.
    Changelog 2026-08-21: match Pine bar order (short entry, close short, long entry,
    close long) so same-bar vol entry plus EMA exit stays flat like Pine.
    """

    def __init__(self, config: BlackSwanVolEmaExitFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._long_legs = 0
        self._short_legs = 0
        self._pending_side: OrderSide | None = None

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
        long_entry, short_entry, close_long, close_short = self._advance(bar, trade=True)
        if self._has_pending():
            return

        if self._pending_side is not None:
            if self.portfolio.is_flat(self.config.instrument_id):
                side = self._pending_side
                self._pending_side = None
                self._enter(side, bar.close.as_double())
            return

        close = bar.close.as_double()
        max_legs = int(self.config.max_pyramid_legs)

        if short_entry:
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._long_legs = 0
                self._short_legs = 1
                self._pending_side = OrderSide.SELL
                return
            if self.portfolio.is_net_short(self.config.instrument_id):
                if self._short_legs < max_legs:
                    self._short_legs += 1
                    self._enter(OrderSide.SELL, close)
            else:
                self._short_legs = 1
                self._enter(OrderSide.SELL, close)

        if close_short and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._short_legs = 0
            if long_entry:
                self._long_legs = 1
                self._pending_side = OrderSide.BUY
            return

        if long_entry:
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._short_legs = 0
                self._long_legs = 1
                self._pending_side = OrderSide.BUY
                return
            if self.portfolio.is_net_long(self.config.instrument_id):
                if self._long_legs < max_legs:
                    self._long_legs += 1
                    self._enter(OrderSide.BUY, close)
            else:
                self._long_legs = 1
                self._enter(OrderSide.BUY, close)

        if close_long and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._long_legs = 0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)

        long_entry = short_entry = close_long = close_short = False
        if self._fast.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            prev_fast = self._prev_fast
            prev_slow = self._prev_slow
            if trade and prev_fast is not None and prev_slow is not None:
                vol = abs(close - open_) / close if close else 0.0
                threshold = float(self.config.volatility_threshold)
                if vol > threshold and close < open_:
                    short_entry = True
                if vol > threshold and close > open_:
                    long_entry = True
                close_short = _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
                close_long = _crossed_under(prev_fast, prev_slow, fast_val, slow_val)
            self._prev_fast = fast_val
            self._prev_slow = slow_val

        return long_entry, short_entry, close_long, close_short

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
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="black-swan-vol-ema-exit-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="black-swan-vol-ema-exit-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._long_legs = 0
        self._short_legs = 0
        self._pending_side = None
