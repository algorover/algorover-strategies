from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


class _Dema:
    """Calculate DEMA from two chained repository-supported EMA indicators."""

    def __init__(self, length: int) -> None:
        self._e1 = ExponentialMovingAverage(length)
        self._e2 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._e1.update_raw(price)
        if not self._e1.initialized:
            return None
        self._e2.update_raw(self._e1.value)
        if not self._e2.initialized:
            return None
        return 2.0 * self._e1.value - self._e2.value

    def reset(self) -> None:
        self._e1.reset()
        self._e2.reset()


class _Tema:
    """Calculate TEMA from three chained repository-supported EMA indicators."""

    def __init__(self, length: int) -> None:
        self._e1 = ExponentialMovingAverage(length)
        self._e2 = ExponentialMovingAverage(length)
        self._e3 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._e1.update_raw(price)
        if not self._e1.initialized:
            return None
        self._e2.update_raw(self._e1.value)
        if not self._e2.initialized:
            return None
        self._e3.update_raw(self._e2.value)
        if not self._e3.initialized:
            return None
        return 3.0 * (self._e1.value - self._e2.value) + self._e3.value

    def reset(self) -> None:
        self._e1.reset()
        self._e2.reset()
        self._e3.reset()


def _crossed_above(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    return previous_a <= previous_b and current_a > current_b


def _crossed_below(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    return previous_a >= previous_b and current_a < current_b


class DemaTemaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dema_length: PositiveInt = 10
    tema_length: PositiveInt = 8
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.68
    max_hold_bars: PositiveInt = 84
    warmup_days: PositiveInt = 5


class DemaTemaCrossover(Strategy):
    """Flip long or short when DEMA(10) crosses TEMA(8) on two-hour closes."""

    def __init__(self, config: DemaTemaCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dema = _Dema(int(config.dema_length))
        self._tema = _Tema(int(config.tema_length))
        self._previous_dema: float | None = None
        self._previous_tema: float | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_dema = self._previous_dema
        previous_tema = self._previous_tema
        dema, tema, ready = self._update(bar)
        if self._holding_limit_reached():
            return
        if not ready or previous_dema is None or previous_tema is None or self._has_pending_orders():
            return

        if _crossed_above(previous_dema, previous_tema, dema, tema):
            self._flip(OrderSide.BUY, bar.close.as_double())
        elif _crossed_below(previous_dema, previous_tema, dema, tema):
            self._flip(OrderSide.SELL, bar.close.as_double())

    def _update(self, bar: Bar) -> tuple[float, float, bool]:
        """Update both indicators and return ``(dema, tema, ready)``."""
        close = bar.close.as_double()
        dema_value = self._dema.update(close)
        tema_value = self._tema.update(close)
        if dema_value is None or tema_value is None:
            return 0.0, 0.0, False
        dema = float(dema_value)
        tema = float(tema_value)
        self._previous_dema = dema
        self._previous_tema = tema
        return dema, tema, True

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _flip(self, side: OrderSide, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        already_on_side = is_long if side == OrderSide.BUY else is_short
        if already_on_side:
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
                strategy_slug="dema-tema-crossover", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-tema-crossover", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._dema.reset()
        self._tema.reset()
        self._previous_dema = None
        self._previous_tema = None
