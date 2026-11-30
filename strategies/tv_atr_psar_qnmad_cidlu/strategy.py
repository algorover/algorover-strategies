from __future__ import annotations
from datetime import timedelta
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-atr-psar-qnmad-cidlu"

class TvAtrPsarQnmadCidluConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    entry_bars: PositiveInt = 1
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class _AtrPsar:
    def __init__(self, start, inc, mx, atr_len):
        self.start, self.inc, self.mx = start, inc, mx
        self.atr = AverageTrueRange(atr_len, ma_type=MovingAverageType.WILDER)
        self.trend_dir = 0
        self.psar = 0.0
        self.af = start
        self.ep = 0.0
        self.trend_bars = 0
        self._i = -1

    def update(self, o, h, l, c):
        self._i += 1
        self.atr.update_raw(h, l, c)
        atr = float(self.atr.value) if self.atr.initialized else abs(h - l)
        prev_dir = self.trend_dir
        prev_psar = self.psar
        if self._i == 0:
            self.trend_dir = 1 if c > o else -1
            self.psar = l if self.trend_dir == 1 else h
            self.ep = h if self.trend_dir == 1 else l
            return self.psar, self.trend_dir, self.trend_bars
        l2s = prev_dir == 1 and c <= prev_psar
        s2l = prev_dir == -1 and c >= prev_psar
        ch = l2s or s2l or self._i == 1
        if l2s:
            self.trend_dir = -1
        elif s2l:
            self.trend_dir = 1
        if l2s:
            self.trend_bars = -1
        elif s2l:
            self.trend_bars = 1
        elif self.trend_dir == 1:
            self.trend_bars = self.trend_bars + 1 if self.trend_bars > 0 else 1
        elif self.trend_dir == -1:
            self.trend_bars = self.trend_bars - 1 if self.trend_bars < 0 else -1
        self.af = self.start if ch else self.af
        if self.trend_dir == 1:
            self.ep = h if ch else max(self.ep, h)
        else:
            self.ep = l if ch else min(self.ep, l)
        if not ch and ((self.trend_dir == 1 and h > self.ep) or (self.trend_dir == -1 and l < self.ep)):
            self.af = min(self.mx, self.af + self.inc)
        if ch:
            self.psar = self.ep
        elif self.trend_dir == 1:
            self.psar = prev_psar + self.af * atr
        else:
            self.psar = prev_psar - self.af * atr
        return self.psar, self.trend_dir, self.trend_bars

class TvAtrPsarQnmadCidlu(Strategy):
    def __init__(self, config: TvAtrPsarQnmadCidluConfig):
        super().__init__(config)
        self.instrument = None
        self._eng = _AtrPsar(config.sar_start, config.sar_increment, config.sar_maximum, int(config.atr_length))

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar):
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        _, _, tb = self._eng.update(o, h, l, c)
        tid = self.config.instrument_id
        eb = int(self.config.entry_bars)
        if tb == eb and not self.portfolio.is_net_long(tid):
            self._open(c, OrderSide.BUY)
        elif tb == -eb and not self.portfolio.is_net_short(tid):
            self._open(c, OrderSide.SELL)

    def _open(self, price: float, side: OrderSide):
        try:
            snap = account_exposure_snapshot(self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price)
            c = self.config
            d = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage, order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction, max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snap.current_equity, current_gross_exposure=snap.current_gross_exposure,
                reserved_open_order_exposure=snap.reserved_open_order_exposure, price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            qty = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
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
