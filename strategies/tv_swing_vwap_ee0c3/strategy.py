from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-swing-vwap-ee0c3"


class TvSwingVwapEe0c3Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    swing_period: PositiveInt = 50
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.5


class TvSwingVwapEe0c3(Strategy):
    """Swing pivot direction long with close on bearish swing regime."""

    def __init__(self, config: TvSwingVwapEe0c3Config) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.swing_period)
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._ph_index = 0
        self._pl_index = 0
        self._bar_index = -1
        self._direction = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        self._bar_index += 1
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < int(self.config.swing_period):
            return
        center = len(self._highs) // 2
        highs = list(self._highs)
        lows = list(self._lows)
        pivot_high = highs[center] == max(highs) and highs.index(max(highs)) == center
        pivot_low = lows[center] == min(lows) and lows.index(min(lows)) == center
        if pivot_high:
            self._ph_index = self._bar_index
        if pivot_low:
            self._pl_index = self._bar_index
        direction = 1 if self._ph_index > self._pl_index else -1
        self._direction = direction
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        if self._exit_pending and self._latch_exit(is_long):
            return
        if direction < 0 and is_long:
            self._latch_exit(True)
            return
        if direction > 0 and not is_long and not self._has_pending():
            self._enter(bar.close.as_double())

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=float(self.instrument.min_quantity) if self.instrument.min_quantity else None,
                min_notional=float(self.instrument.min_notional) if self.instrument.min_notional else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error)
            return None
        emit_order_sizing_approved(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), context={"quantity": float(quantity)})
        return quantity

    def _latch_exit(self, in_position: bool) -> bool:
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
