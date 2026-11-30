from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-ttptsl-41jwa"


def crossed_over(p_a, p_b, a, b):
    return p_a <= p_b and a > b


def crossed_under(p_a, p_b, a, b):
    return p_a >= p_b and a < b


def ema_next(prev, value, period):
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev

class TvTtptsl41jwaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma: PositiveInt = 21
    slow_ma: PositiveInt = 49
    take_profit_pct: PositiveFloat = 10.0
    trail_distance_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36

class TvTtptsl41jwa(Strategy):
    def __init__(self, config: TvTtptsl41jwaConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self.signal_bar_type = config.bar_type
        self._fast = self._slow = self._pf = self._ps = None
        self._tp_armed = False
        self._trail_stop = None
        self._stop_price = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.signal_bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        pf, ps = self._pf, self._ps
        self._fast = ema_next(self._fast, close, int(self.config.fast_ma))
        self._slow = ema_next(self._slow, close, int(self.config.slow_ma))
        long_sig = pf is not None and crossed_over(pf, ps, self._fast, self._slow)
        short_sig = pf is not None and crossed_under(pf, ps, self._fast, self._slow)
        self._pf, self._ps = self._fast, self._slow
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long and (short_sig or (self._stop_price and bar.low.as_double() <= self._stop_price) or (self._trail_stop and bar.low.as_double() <= self._trail_stop)):
            self.close_all_positions(trade_id, reduce_only=True)
            self._tp_armed = False
            return
        if is_short and (long_sig or (self._stop_price and bar.high.as_double() >= self._stop_price) or (self._trail_stop and bar.high.as_double() >= self._trail_stop)):
            self.close_all_positions(trade_id, reduce_only=True)
            self._tp_armed = False
            return
        if self._has_pending():
            return
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            self._tp_armed = False
            self._trail_stop = None
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_price = close * (1.0 + float(self.config.stop_loss_pct) / 100.0)
            self._tp_armed = False
            self._trail_stop = None
        if is_long and not self._tp_armed and close >= close * (1.0 + float(self.config.take_profit_pct) / 100.0):
            self._tp_armed = True
        if is_short and not self._tp_armed and close <= close * (1.0 - float(self.config.take_profit_pct) / 100.0):
            self._tp_armed = True
        if self._tp_armed:
            if is_long:
                candidate = close * (1.0 - float(self.config.trail_distance_pct) / 100.0)
                self._trail_stop = candidate if self._trail_stop is None else max(self._trail_stop, candidate)
            if is_short:
                candidate = close * (1.0 + float(self.config.trail_distance_pct) / 100.0)
                self._trail_stop = candidate if self._trail_stop is None else min(self._trail_stop, candidate)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=qty))

    def _qty(self, price: float):
        try:
            snap = account_exposure_snapshot(self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price)
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage, order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction, max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snap.current_equity, current_gross_exposure=snap.current_gross_exposure,
                reserved_open_order_exposure=snap.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            qty = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=float(qty), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity) if self.instrument.min_quantity else None),
                min_notional=(float(self.instrument.min_notional) if self.instrument.min_notional else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error)
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snap.current_equity,
                "current_gross_exposure": snap.current_gross_exposure,
                "reserved_open_order_exposure": snap.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(qty),
                "actual_notional": minimums.actual_notional,
            },
        )
        return qty
