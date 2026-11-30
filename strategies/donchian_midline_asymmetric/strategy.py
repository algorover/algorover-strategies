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


STRATEGY_SLUG = "donchian-midline-asymmetric"


class DonchianMidlineAsymmetricConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dc_period: PositiveInt = 20
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class DonchianMidlineAsymmetric(Strategy):
    """Donchian midline stance with asymmetric rail exits.

    FMZ index 3642 (Trend-Following-Moving-Average-Strategy.md). Pine
    ``dcUpper/Lower = highest/lowest(close, dcPeriod)[1]`` with plot offset 1;
    long when ``close > dcAverage``, close long when ``close < dcLower``; short
    when ``close < dcAverage``, close short when ``close > dcAverage``. Source
    ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    2026-08-17: midline uses ``highest(close,n)[1]`` (prior n closes), not an
    extra stored bar lag; pending gates new entries only.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite midline signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders; it never opens while the opposite side is live.
    The source midline/rail exits remain the loss exits.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and close-then-open flip.
    """

    def __init__(self, config: DonchianMidlineAsymmetricConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.dc_period)
        self._closes: deque[float] = deque(maxlen=length + 1)
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signals is None:
            return
        long_entry, exit_long, short_entry, exit_short = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        pending = self._has_pending()

        if long_entry:
            if is_short:
                # Close the opposite side first; open only once actually flat.
                self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long and not pending:
                self._enter(OrderSide.BUY, close)
        elif short_entry:
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_short and not pending:
                self._enter(OrderSide.SELL, close)
        elif exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif exit_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        length = int(self.config.dc_period)
        if len(self._closes) < length + 1:
            return None
        window = list(self._closes)[:-1]
        dc_upper = max(window)
        dc_lower = min(window)
        dc_mid = (dc_upper + dc_lower) / 2.0
        if not trade:
            return None
        long_entry = close > dc_mid
        exit_long = close < dc_lower
        short_entry = close < dc_mid
        exit_short = close > dc_mid
        return long_entry, exit_long, short_entry, exit_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._deferred_entry = None
        self._closes.clear()
