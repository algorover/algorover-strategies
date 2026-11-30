from __future__ import annotations

STRATEGY_SLUG = "tv-two-tp-czfv"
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

class TvTwoTpCzfvConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_len: PositiveInt = 10
    wma_len: PositiveInt = 20
    tp1_pct: PositiveFloat = 0.012
    tp2_pct: PositiveFloat = 0.024
    sl_pct: PositiveFloat = 0.012
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class TvTwoTpCzfv(Strategy):
    def __init__(self, config):
        super().__init__(config)
        self.instrument = None
        self.ema = ExponentialMovingAverage(config.ema_len)
        self._wma = deque(maxlen=config.wma_len)
        self._pe = self._pw = None
        self._entry = None
        self._tp1_hit = False

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def _wma_val(self):
        data = list(self._wma)
        if len(data) < len(self._wma):
            return None
        weights = range(1, len(data) + 1)
        return sum(d * w for d, w in zip(data, weights)) / sum(weights)

    def on_bar(self, bar: Bar):
        if bar.bar_type != self.config.bar_type or not self.instrument:
            return
        c, h, l = bar.close.as_double(), bar.high.as_double(), bar.low.as_double()
        self.ema.update_raw(c)
        self._wma.append(c)
        w = self._wma_val()
        if w is None or not self.ema.initialized:
            return
        e = float(self.ema.value)
        cross_up = self._pe is not None and _xover(self._pe, self._pw, e, w)
        cross_dn = self._pe is not None and _xund(self._pe, self._pw, e, w)
        self._pe, self._pw = e, w
        if cross_up and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry = c
            self._tp1_hit = False
            self._open(c, OrderSide.BUY)
        elif cross_dn and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry = c
            self._tp1_hit = False
            self._open(c, OrderSide.SELL)
        if self._entry and self.portfolio.is_net_long(self.config.instrument_id):
            tp1 = self._entry * (1 + float(self.config.tp1_pct))
            tp2 = self._entry * (1 + float(self.config.tp2_pct))
            sl = self._entry * (1 - float(self.config.sl_pct))
            if l <= sl or h >= tp2:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry = None
            elif not self._tp1_hit and h >= tp1:
                self._tp1_hit = True
        elif self._entry and self.portfolio.is_net_short(self.config.instrument_id):
            tp1 = self._entry * (1 - float(self.config.tp1_pct))
            tp2 = self._entry * (1 - float(self.config.tp2_pct))
            sl = self._entry * (1 + float(self.config.sl_pct))
            if h >= sl or l <= tp2:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry = None
            elif not self._tp1_hit and l <= tp1:
                self._tp1_hit = True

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
