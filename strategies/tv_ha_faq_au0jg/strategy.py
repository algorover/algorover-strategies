from __future__ import annotations
from collections import deque
from datetime import timedelta
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-ha-faq-au0jg"

class TvHaFaqAu0jgConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 25
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class TvHaFaqAu0jg(Strategy):
    """PineCoders FAQ demo: slow/fast SMA cross on chart prices (useHA=false default)."""

    def __init__(self, config: TvHaFaqAu0jgConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast: deque[float] = deque(maxlen=int(config.fast_length))
        self._slow: deque[float] = deque(maxlen=int(config.slow_length))
        self._pf: float | None = None
        self._ps: float | None = None

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def _sma(self, buf: deque[float]) -> float | None:
        return None if len(buf) < buf.maxlen else sum(buf) / len(buf)

    def on_bar(self, bar: Bar):
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c = bar.close.as_double()
        self._fast.append(c)
        self._slow.append(c)
        fast = self._sma(self._fast)
        slow = self._sma(self._slow)
        if fast is None or slow is None or self._pf is None or self._ps is None:
            self._pf, self._ps = fast, slow
            return
        long_sig = self._pf <= self._ps and fast > slow
        short_sig = self._pf >= self._ps and fast < slow
        self._pf, self._ps = fast, slow
        tid = self.config.instrument_id
        if long_sig:
            if self.portfolio.is_net_short(tid):
                self.close_all_positions(tid, reduce_only=True)
            if not self.portfolio.is_net_long(tid):
                self._open(c, OrderSide.BUY)
        elif short_sig:
            if self.portfolio.is_net_long(tid):
                self.close_all_positions(tid, reduce_only=True)
            if not self.portfolio.is_net_short(tid):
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
