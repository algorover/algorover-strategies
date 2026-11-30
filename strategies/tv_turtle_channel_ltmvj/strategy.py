from __future__ import annotations
from collections import deque
from datetime import timedelta
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-turtle-channel-ltmvj"

class TvTurtleChannelLtmvjConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enter_period: PositiveInt = 20
    exit_period: PositiveInt = 10
    atr_mult: PositiveFloat = 2.0
    atr_period: PositiveInt = 20
    direction_long: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class TvTurtleChannelLtmvj(Strategy):
    def __init__(self, config: TvTurtleChannelLtmvjConfig):
        super().__init__(config)
        self.instrument = None
        ep, xp = int(config.enter_period), int(config.exit_period)
        self._highs = deque(maxlen=ep + 1)
        self._lows = deque(maxlen=xp + 1)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._stop_ema = ExponentialMovingAverage(3)
        self._prev_stop: float | None = None

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar):
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._atr.update_raw(h, l, c)
        if len(self._highs) <= self._highs.maxlen - 1 or not self._atr.initialized:
            return
        upper = max(list(self._highs)[:-1])
        lower = min(list(self._lows)[:-1])
        stop_raw = c - float(self.config.atr_mult) * float(self._atr.value) if self.config.direction_long else c + float(self.config.atr_mult) * float(self._atr.value)
        self._stop_ema.update_raw(stop_raw)
        stop = float(self._stop_ema.value)
        prev_stop = self._prev_stop
        self._prev_stop = stop
        tid = self.config.instrument_id
        long = self.config.direction_long
        break_up = c >= upper
        break_dn = c <= lower
        stop_hit = prev_stop is not None and ((long and c <= prev_stop) or (not long and c >= prev_stop))
        if long and break_up and not self.portfolio.is_net_long(tid):
            self._open(c, OrderSide.BUY)
        elif long and (break_dn or stop_hit) and self.portfolio.is_net_long(tid):
            self.close_all_positions(tid, reduce_only=True)
        elif not long and break_dn and not self.portfolio.is_net_short(tid):
            self._open(c, OrderSide.SELL)
        elif not long and (break_up or stop_hit) and self.portfolio.is_net_short(tid):
            self.close_all_positions(tid, reduce_only=True)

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
