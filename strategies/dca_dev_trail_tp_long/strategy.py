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


class DcaDevTrailTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 0.6
    trailing_pct: PositiveFloat = 0.1
    max_dca_orders: PositiveInt = 10
    price_deviation_pct: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.03
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.15
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 30


class DcaDevTrailTpLong(Strategy):
    """Long-only DCA on percent dips with a trailing take-profit after the last buy.

    FMZ index 4517 (DCA-Strategy-with-Trailing-Take-Profit.md). Buy while
    ``buyCount < maxDCAOrders`` and price is 1% below the last buy (or the first
    bar when last buy is empty). After close exceeds last buy by
    ``takeProfitPercent``, arm a trail at ``close * (1 - trailingPercent/100)``
    and ratchet it up; exit when close drops through the trail, but only while
    still above the take-profit threshold (Pine skips the sell block otherwise).
    Each leg uses managed ``initial_capital * leverage * order_fraction``
    (Pine ``percent_of_equity`` 10% per entry). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: DcaDevTrailTpLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._last_buy_price: float | None = None
        self._buy_count = 0
        self._initial_buy_price: float | None = None
        self._trail_stop_price: float | None = None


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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        signals = self._advance(close, trade=True)
        if signals is None:
            return
        hit_trail = signals["hit_trail"]
        want_add = signals["add"]
        new_trail = signals["trail"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._held_bars += 1
            if hit_trail or self._exit_pending or self._held_bars >= self.config.max_hold_bars:
                self._exit_pending = True
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if self._has_pending():
            return
        if not is_long and (self._exit_pending or self._buy_count):
            self._reset_cycle()
            return
        if want_add:
            if self._enter(close):
                self._last_buy_price = close
                self._buy_count += 1
                if self._initial_buy_price is None:
                    self._initial_buy_price = close
        if new_trail is not None:
            self._trail_stop_price = new_trail

    def _advance(self, close: float, *, trade: bool) -> dict[str, object] | None:
        max_orders = int(self.config.max_dca_orders)
        deviation = float(self.config.price_deviation_pct) / 100.0
        take_profit = float(self.config.take_profit_pct) / 100.0
        trailing = float(self.config.trailing_pct) / 100.0
        want_add = self._buy_count < max_orders and (
            self._last_buy_price is None or close < self._last_buy_price * (1.0 - deviation)
        )
        new_trail: float | None = None
        hit_trail = False
        last = self._last_buy_price
        if last is not None and close > last * (1.0 + take_profit):
            trail = self._trail_stop_price
            if trail is None or close > trail:
                trail = close * (1.0 - trailing)
            new_trail = trail
            if close < trail:
                hit_trail = True
        if not trade:
            return None
        return {"add": want_add, "hit_trail": hit_trail, "trail": new_trail}

    def _reset_cycle(self) -> None:
        self._last_buy_price = None
        self._buy_count = 0
        self._initial_buy_price = None
        self._trail_stop_price = None
        self._held_bars = 0
        self._exit_pending = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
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
                strategy_slug="dca-dev-trail-tp-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dca-dev-trail-tp-long", instrument_id=str(self.config.instrument_id),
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
        self._reset_cycle()
