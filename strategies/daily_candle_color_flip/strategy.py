from __future__ import annotations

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


class DailyCandleColorFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_open_factor: PositiveFloat = 0.001
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.35
    warmup_days: PositiveInt = 5


class DailyCandleColorFlip(Strategy):
    """Prior-day candle color long-short flip with open-scaled stop.

    FMZ index 4701 (Daily-Breakout-Strategy.md). Long when prior daily candle is
    green (``open[1] < close[1]``), short when red; ``strategy.exit`` loss equals
    ``0.001 * lastDayOpen * tradeSize`` converted to entry stop distance
    ``stop_loss_open_factor * prev_open / close``. Long/short flip. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog:
    - 2026-08-19: initial port; Pine qty sizing replaced by notional_fraction.
    - 2026-08-19: stop distance uses prior signal-day open, not current bar open.
    """

    def __init__(self, config: DailyCandleColorFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_open_factor < 1:
            raise ValueError("stop_loss_open_factor must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._exit_pending = False
        self._stop_price = 0.0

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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        buy_sig, sell_sig, signal_day_open = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            stop_hit = self._stop_price > 0.0 and (
                (is_long and low <= self._stop_price) or (is_short and high >= self._stop_price))
            opposite = (is_long and sell_sig) or (is_short and buy_sig)
            if self._exit_pending or stop_hit or opposite:
                self._exit_pending = True
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._exit_pending = False
        if signal_day_open is not None:
            if buy_sig:
                self._enter(OrderSide.BUY, close, signal_day_open)
            elif sell_sig:
                self._enter(OrderSide.SELL, close, signal_day_open)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()

        buy_sig = sell_sig = False
        signal_day_open: float | None = None
        if self._prev_open is not None and self._prev_close is not None:
            signal_day_open = self._prev_open
            buy_sig = self._prev_open < self._prev_close
            sell_sig = self._prev_open > self._prev_close

        self._prev_open = open_px
        self._prev_close = close
        if not trade:
            return None
        return buy_sig, sell_sig, signal_day_open

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, signal_day_open: float) -> None:
        dist = float(self.config.stop_loss_open_factor) * signal_day_open
        stop = price - dist if side == OrderSide.BUY else price + dist
        if stop <= 0.0:
            return
        quantity = self._qty(price)
        if quantity is not None:
            self._stop_price = stop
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
                strategy_slug="daily-candle-color-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-candle-color-flip", instrument_id=str(self.config.instrument_id),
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
        self._prev_open = None
        self._prev_close = None
        self._exit_pending = False
        self._stop_price = 0.0
