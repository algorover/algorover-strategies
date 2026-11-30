from __future__ import annotations

STRATEGY_SLUG = "tv-vxd-cloud-21bc"
from collections import deque
from datetime import timedelta
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex, WeightedMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

def _xover(pa, pb, a, b):
    return pa <= pb and a > b

def _xund(pa, pb, a, b):
    return pa >= pb and a < b

class TvVxdCloud21bcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class TvVxdCloud21bc(Strategy):
    def __init__(self, config):
        super().__init__(config)
        self.instrument = None
        self.ema_fast = ExponentialMovingAverage(30)
        self.ema_slow = ExponentialMovingAverage(200)
        self.rsi = RelativeStrengthIndex(25)
        self._alpha = 2.0 / 31.0
        self._up1 = self._up2 = self._dn1 = self._dn2 = None
        self._cloud_ma = None
        self._prev_cloud = 0
        self._prev_clohi = self._prev_clolo = None

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar):
        if bar.bar_type != self.config.bar_type or not self.instrument:
            return
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self.ema_fast.update_raw(c)
        self.ema_slow.update_raw(c)
        self.rsi.update_raw(c)
        if not self.ema_fast.initialized:
            return
        up1 = self._up1 if self._up1 is not None else c
        up2 = self._up2 if self._up2 is not None else c * c
        dn1 = self._dn1 if self._dn1 is not None else c
        dn2 = self._dn2 if self._dn2 is not None else c * c
        up1 = max(c, o, up1 - (up1 - c) * self._alpha)
        up2 = max(c * c, o * o, up2 - (up2 - c * c) * self._alpha)
        dn1 = min(c, o, dn1 + (c - dn1) * self._alpha)
        dn2 = min(c * c, o * o, dn2 + (c * c - dn2) * self._alpha)
        bull = max(0.0, (dn2 - dn1 * dn1)) ** 0.5
        bear = max(0.0, (up2 - up1 * up1)) ** 0.5
        linreg = float(self.ema_fast.value)
        clohi = max(float(self.ema_fast.value), linreg)
        clolo = min(float(self.ema_fast.value), linreg)
        green = c > clohi
        red = c < clolo
        if bull > bear:
            self._cloud_ma = clolo if self._cloud_ma is None else max(clolo, self._cloud_ma)
        elif bear > bull:
            self._cloud_ma = clohi if self._cloud_ma is None else min(clohi, self._cloud_ma)
        ma = self._cloud_ma if self._cloud_ma is not None else c
        rising = self._prev_clohi is not None and ma > self._prev_clohi
        falling = self._prev_clohi is not None and ma < self._prev_clohi
        cloud = 1 if rising else (-1 if falling else self._prev_cloud)
        self._prev_cloud = cloud
        self._prev_clohi = ma
        turn_up = self._prev_cloud == 1 and cloud == 1 and (self._prev_clolo or 0) != 1
        if cloud > 0 and green and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif cloud < 0 and red and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.SELL)
        elif cloud < 0 and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif cloud > 0 and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._prev_clolo = cloud

    def _open(self, price: float, side):
        if self.instrument is None:
            return
        try:
            snap = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price
            )
            c = self.config
            d = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snap.current_equity,
                current_gross_exposure=snap.current_gross_exposure,
                reserved_open_order_exposure=snap.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            qty = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True)
            )
            minimums = validate_order_minimums(
                quantity=float(qty),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity) if self.instrument.min_quantity else None),
                min_notional=(float(self.instrument.min_notional) if self.instrument.min_notional else None),
            )
            emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": d.target_notional,
                "current_equity": snap.current_equity,
                "current_gross_exposure": snap.current_gross_exposure,
                "reserved_open_order_exposure": snap.reserved_open_order_exposure,
                "maximum_notional": d.maximum_notional,
                "quantity": float(qty),
                "actual_notional": minimums.actual_notional,
            },
        )
            self.submit_order(self.order_factory.market(self.config.instrument_id, side, qty))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
