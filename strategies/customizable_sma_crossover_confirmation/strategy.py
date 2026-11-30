from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


VALID_SMA_LENGTHS = frozenset({5, 10, 20, 50, 100, 200})


def calculate_signals(
    *,
    previous_close: float,
    previous_short_sma: float,
    close: float,
    short_sma: float,
    long_sma: float,
) -> tuple[bool, bool]:
    """Return the executable Pine buy and sell signals for one completed bar."""
    crossed_above_short = previous_close <= previous_short_sma and close > short_sma
    crossed_below_short = previous_close >= previous_short_sma and close < short_sma
    buy_signal = crossed_above_short and close > long_sma and previous_close <= long_sma
    sell_signal = crossed_below_short and close < long_sma and previous_close >= long_sma
    return buy_signal, sell_signal


class CustomizableSmaCrossoverConfirmationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 20
    long_length: PositiveInt = 50
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.61
    max_hold_bars: PositiveInt = 84
    warmup_days: PositiveInt = 17


class CustomizableSmaCrossoverConfirmation(Strategy):
    """Trade close/SMA crossover signals with the source long-SMA checks.

    The executable Pine enters long on ``buySignal`` and short on ``sellSignal``.
    Its separately declared confirmation variables are unused and therefore do
    not affect this port. Opposite signals close the current side before entry.
    """

    def __init__(self, config: CustomizableSmaCrossoverConfirmationConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds the exposure envelope")
        self._held_bars = 0
        if int(config.short_length) not in VALID_SMA_LENGTHS:
            raise ValueError("short_length must match a source SMA option")
        if int(config.long_length) not in VALID_SMA_LENGTHS:
            raise ValueError("long_length must match a source SMA option")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_sma = SimpleMovingAverage(int(config.short_length))
        self._long_sma = SimpleMovingAverage(int(config.long_length))
        self._previous_close: float | None = None
        self._previous_short_sma: float | None = None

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

        buy_signal, sell_signal = self._advance(bar, trade=True)
        if self._holding_limit_reached():
            return
        if not buy_signal and not sell_signal:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if buy_signal:
            if self._has_pending():
                return
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
            return

        if sell_signal:
            if self._has_pending():
                return
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_short_sma = self._previous_short_sma
        self._short_sma.update_raw(close)
        self._long_sma.update_raw(close)

        buy_signal = sell_signal = False
        if (
            trade
            and self._short_sma.initialized
            and self._long_sma.initialized
            and previous_close is not None
            and previous_short_sma is not None
        ):
            buy_signal, sell_signal = calculate_signals(
                previous_close=previous_close,
                previous_short_sma=previous_short_sma,
                close=close,
                short_sma=float(self._short_sma.value),
                long_sma=float(self._long_sma.value),
            )

        if self._short_sma.initialized and self._long_sma.initialized:
            self._previous_close = close
            self._previous_short_sma = float(self._short_sma.value)
        return buy_signal, sell_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
                strategy_slug="customizable-sma-crossover-confirmation", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="customizable-sma-crossover-confirmation", instrument_id=str(self.config.instrument_id),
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
        self._short_sma.reset()
        self._long_sma.reset()
        self._previous_close = None
        self._previous_short_sma = None
