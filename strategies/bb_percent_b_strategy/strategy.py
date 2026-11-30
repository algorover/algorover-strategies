from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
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


SignalAction = Literal["enter_long", "enter_short", "exit", "hold"]


class BbPercentBStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration matching the FMZ BB%B strategy defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 21
    stddev_multiplier: PositiveFloat = 2.0
    overbought: float = 1.2
    overbought_close: float = 1.0
    oversold: float = -0.2
    oversold_close: float = 0.2
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 4


class BbPercentBStrategy(Strategy):
    """Trade reversals at the FMZ BB%B entry and exit thresholds."""

    def __init__(self, config: BbPercentBStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.stddev_multiplier)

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
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_indicator(bar)
        bbr = self._percent_b(bar.close.as_double())
        if bbr is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._loss_exit_hit(
            bar.close.as_double(),
            entry_price=self._average_entry_price(),
            is_long=is_long,
            is_short=is_short,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        action = self._signal_for_state(bbr, is_long=is_long, is_short=is_short)
        if action == "exit":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "enter_long":
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif action == "enter_short":
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_indicator(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)

    def _percent_b(self, close: float) -> float | None:
        """Return BB%B, or None until warm-up or when band width is zero."""
        if not self.bollinger.initialized:
            return None
        width = self.bollinger.upper - self.bollinger.lower
        if width == 0.0:
            return None
        return (close - self.bollinger.lower) / width

    def _signal_for_state(self, bbr: float, *, is_long: bool, is_short: bool) -> SignalAction:
        """Return one deterministic action for the current net position state."""
        if is_long:
            return "exit" if bbr >= self.config.oversold_close else "hold"
        if is_short:
            return "exit" if bbr <= self.config.overbought_close else "hold"
        if bbr < self.config.oversold:
            return "enter_long"
        if bbr > self.config.overbought:
            return "enter_short"
        return "hold"

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Return a managed, instrument-rounded opening quantity."""
        assert self.instrument is not None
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
                strategy_slug="bb-percent-b-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-percent-b-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _loss_exit_hit(
        self,
        close: float,
        *,
        entry_price: float | None,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        if entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (is_long and close <= entry_price * (1.0 - stop_fraction)) or (
            is_short and close >= entry_price * (1.0 + stop_fraction)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
