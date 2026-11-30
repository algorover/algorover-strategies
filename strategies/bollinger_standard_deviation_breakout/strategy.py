from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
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


class BollingerStandardDeviationBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configure the close-based Bollinger regime breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 55
    multiplier: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 1


class BollingerStandardDeviationBreakoutStrategy(Strategy):
    """Reverse positions when the most recent band breach changes sides."""

    def __init__(self, config: BollingerStandardDeviationBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._breach_regime = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_state(bar.close.as_double())
        if signal == 0:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        current_direction = self._current_direction()
        if self._loss_exit_hit(bar.close.as_double(), current_direction):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal == current_direction:
            return

        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        self._submit_market_order(
            side,
            bar.close.as_double(),
            close_quantity=self._open_quantity() if current_direction != 0 else 0.0,
        )

    def _update_state(self, close: float) -> int:
        """Update the bands and return a new direction only on a regime change."""
        self.bollinger.update_raw(close, close, close)
        if not self.bollinger.initialized:
            return 0

        next_regime = self._next_breach_regime(
            current_regime=self._breach_regime,
            close=close,
            upper=self.bollinger.upper,
            lower=self.bollinger.lower,
        )
        if next_regime == self._breach_regime:
            return 0
        self._breach_regime = next_regime
        return next_regime

    @staticmethod
    def _next_breach_regime(
        *,
        current_regime: int,
        close: float,
        upper: float,
        lower: float,
    ) -> int:
        """Return -1, 0, or 1 based on the most recently breached band."""
        if close > upper:
            return 1
        if close < lower:
            return -1
        return current_regime

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_order(
        self,
        side: OrderSide,
        price: float,
        *,
        close_quantity: float = 0.0,
    ) -> None:
        """Submit one managed target or atomic netting reversal market order."""
        assert self.instrument is not None
        quantity = self._position_quantity(price, close_quantity=close_quantity)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _position_quantity(self, price: float, *, close_quantity: float = 0.0):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity + max(float(close_quantity), 0.0),
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bollinger-standard-deviation-breakout",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="bollinger-standard-deviation-breakout",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _loss_exit_hit(self, close: float, side: int) -> bool:
        entry_price = self._average_entry_price()
        if side == 0 or entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return close <= entry_price * (1.0 - stop_fraction) if side > 0 else close >= entry_price * (1.0 + stop_fraction)

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._breach_regime = 0
