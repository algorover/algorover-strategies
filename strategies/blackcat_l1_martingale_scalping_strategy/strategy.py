from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


class BlackcatL1MartingaleScalpingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit: PositiveFloat = 1.03
    stop_loss: PositiveFloat = 0.95
    trading_mode: str = "Long"
    warmup_days: PositiveInt = 1
    max_total_exposure_fraction: PositiveFloat = 0.002934


class BlackcatL1MartingaleScalpingStrategy(Strategy):
    """Port the FMZ 3/8 SMA state strategy with five same-side entries.

    The Pine variables holding stop and target prices are initialized to zero on
    every bar. Consequently, while a position exists, their price expression is
    always true for positive markets and an exit still requires the opposite SMA
    state. The source parameters remain configurable, but they do not introduce
    an independent stop or take-profit order.
    """

    _MAX_ENTRIES = 5
    _TRADING_MODES = {"Long", "Short", "BiDir"}

    def __init__(self, config: BlackcatL1MartingaleScalpingStrategyConfig) -> None:
        super().__init__(config)
        if config.trading_mode not in self._TRADING_MODES:
            raise ValueError("trading_mode must be Long, Short, or BiDir")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma3 = SimpleMovingAverage(3)
        self._sma8 = SimpleMovingAverage(8)
        self._entry_count = 0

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        state = self._advance(close)
        if state is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._entry_count = 0

        above, below = state
        if is_long:
            if below:
                self._close_position()
            elif self._entry_count < self._MAX_ENTRIES:
                self._enter(OrderSide.BUY, close)
            return

        if is_short:
            if above:
                self._close_position()
            elif self._entry_count < self._MAX_ENTRIES:
                self._enter(OrderSide.SELL, close)
            return

        if above and self.config.trading_mode in {"Long", "BiDir"}:
            self._enter(OrderSide.BUY, close)
        elif below and self.config.trading_mode in {"Short", "BiDir"}:
            self._enter(OrderSide.SELL, close)

    def _advance(self, close: float) -> tuple[bool, bool] | None:
        """Update both averages and return the current above/below states."""
        self._sma3.update_raw(close)
        self._sma8.update_raw(close)
        if not self._sma8.initialized:
            return None
        sma3 = float(self._sma3.value)
        sma8 = float(self._sma8.value)
        return sma3 > sma8, sma3 < sma8

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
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
        self._entry_count += 1

    def _quantity(self, price: float):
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
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="blackcat-l1-martingale-scalping-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="blackcat-l1-martingale-scalping-strategy",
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

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_count = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma3.reset()
        self._sma8.reset()
        self._entry_count = 0
