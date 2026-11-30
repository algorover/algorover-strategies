from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "donchian-sticky-wick-long"


class DonchianStickyWickLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianStickyWickLong(Strategy):
    """Long-only sticky bull/bear Donchian wick entry with percent stop.

    FMZ index 4567 (强势趋势突破策略Strong-Trend-Breakout-Strategy.md).
    Overview says breakout above the high; executable Pine is long-only
    ``strategy.entry`` when ``low < lowest(down, length)``, where ``up``/``down``
    stick to the last bullish high / bearish low. Take-profit limit is
    ``highest(up)``; stop is ``close * (1 - stop_loss_pct)`` refreshed every bar
    (Pine input 1.0 is percent). Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one long position at a time. The existing percent stop and
    take-profit are the risk exit: once a live position hits either, open orders are
    cancelled and the position is closed reduce-only through a latch that holds (no
    entries) until actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and bracket exit latch.
    """

    def __init__(self, config: DonchianStickyWickLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct is a fraction and must be in [0.0001, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        self._ups: deque[float] = deque(maxlen=length)
        self._downs: deque[float] = deque(maxlen=length)
        self._up: float | None = None
        self._down: float | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._exit_pending = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        state = self._advance(bar)
        if state is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        wick_down = bool(state["wick_down"])
        highest = float(state["highest"])
        entered = False
        if wick_down and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)
            is_long = True
            entered = True
        if is_long:
            self._take_profit_price = highest
            if self._stop_price is None:
                self._stop_price = close * (1.0 - float(self.config.stop_loss_pct))
            if self._hit_exit(high, low, close):
                # Source behaviour on the entry bar: the market entry has not filled yet,
                # so there is nothing to close; only the bracket is reset.
                if not entered:
                    self._latch_exit(True)
                self._clear_bracket()
            else:
                self._stop_price = close * (1.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        if close > open_px:
            self._up = high
        elif self._up is None:
            self._up = 0.0
        if close < open_px:
            self._down = low
        elif self._down is None:
            self._down = 0.0
        self._ups.append(self._up)
        self._downs.append(self._down)
        length = int(self.config.length)
        if len(self._ups) < length:
            return None
        highest = max(self._ups)
        lowest = min(self._downs)
        return {"wick_down": low < lowest, "highest": highest}

    def _hit_exit(self, high: float, low: float, close: float) -> bool:
        tp = self._take_profit_price
        sl = self._stop_price
        if tp is not None and (high >= tp or close >= tp):
            return True
        if sl is not None and (low <= sl or close <= sl):
            return True
        return False

    def _clear_bracket(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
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
        self._exit_pending = False
        self._ups.clear()
        self._downs.clear()
        self._up = None
        self._down = None
        self._clear_bracket()
