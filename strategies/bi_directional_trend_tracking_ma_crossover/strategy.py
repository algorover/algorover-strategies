from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class _Signals:
    """Return structure for one completed source bar."""

    enter_long: bool = False
    close_long: bool = False


class _SignalEngine:
    """Track the completed-bar ALMA state used by the Pine strategy."""

    def __init__(self, config: BiDirectionalTrendTrackingMaCrossoverConfig) -> None:
        self.config = config
        self._opens: list[float] = []
        self._closes: list[float] = []
        self._bullish: bool | None = None

    @staticmethod
    def alma(values: list[float], period: int, offset: float, sigma: float) -> float:
        """Return ALMA for the newest window with TradingView weight placement."""
        window = values[-period:]
        center = offset * (period - 1)
        width = period / sigma
        weights = [
            math.exp(-((index - center) ** 2) / (2.0 * width * width))
            for index in range(period)
        ]
        return sum(
            value * weight
            for value, weight in zip(window, weights, strict=True)
        ) / sum(weights)

    def update(self, open_price: float, close_price: float) -> _Signals:
        self._opens.append(open_price)
        self._closes.append(close_price)
        period = int(self.config.alma_period)
        if len(self._closes) < period:
            return _Signals()

        open_alma = self.alma(
            self._opens,
            period,
            float(self.config.alma_offset),
            float(self.config.alma_sigma),
        )
        close_alma = self.alma(
            self._closes,
            period,
            float(self.config.alma_offset),
            float(self.config.alma_sigma),
        )
        bullish = close_alma >= open_alma
        changed = bullish if self._bullish is None else bullish != self._bullish
        self._bullish = bullish
        return _Signals(
            enter_long=changed and bullish,
            close_long=changed and not bullish,
        )


class BiDirectionalTrendTrackingMaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    alma_period: PositiveInt = 18
    alma_sigma: PositiveFloat = 1.0
    alma_offset: PositiveFloat = 0.88
    max_total_exposure_fraction: PositiveFloat = 0.03
    warmup_days: PositiveInt = 30


class BiDirectionalTrendTrackingMaCrossover(Strategy):
    """Trade long-only state changes between daily open and close ALMAs.

    The source computes several trend overlays, but its active order conditions
    use only the moving-average state change. Short entries and fixed exits are
    disabled in the source defaults, so bearish changes only close a long.
    """

    def __init__(self, config: BiDirectionalTrendTrackingMaCrossoverConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(config)
        self._pending_long = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._signals.update(data.open.as_double(), data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals.update(
            bar.open.as_double(),
            bar.close.as_double(),
        )
        if self._has_pending():
            return

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._pending_long:
            if self.portfolio.is_flat(instrument_id):
                self._pending_long = False
                self._enter_long(bar.close.as_double())
            return
        if signals.close_long and is_long:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if signals.enter_long and not is_long:
            if self.portfolio.is_net_short(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
                self._pending_long = True
                return
            self._enter_long(bar.close.as_double())

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bi-directional-trend-tracking-ma-crossover",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bi-directional-trend-tracking-ma-crossover",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = _SignalEngine(self.config)
        self._pending_long = False
