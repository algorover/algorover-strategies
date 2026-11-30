from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-dynamic-risk-management"


def _crossover_signal(
    previous_short: float,
    previous_long: float,
    short: float,
    long: float,
) -> int:
    """Return 1 for an upward cross, -1 for a downward cross, or 0."""
    if short > long and previous_short <= previous_long:
        return 1
    if short < long and previous_short >= previous_long:
        return -1
    return 0


def _exit_prices(
    entry_price: float,
    stop_loss_percent: float,
    take_profit_percent: float,
    *,
    is_long: bool,
) -> tuple[float, float]:
    """Return stop-loss and take-profit prices anchored to the signal close."""
    stop_fraction = stop_loss_percent / 100.0
    take_fraction = take_profit_percent / 100.0
    if is_long:
        return (
            entry_price * (1.0 - stop_fraction),
            entry_price * (1.0 + take_fraction),
        )
    return (
        entry_price * (1.0 + stop_fraction),
        entry_price * (1.0 - take_fraction),
    )


class DualMovingAverageCrossoverDynamicRiskManagementConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_percent: PositiveFloat = 1.0
    take_profit_percent: PositiveFloat = 2.0
    short_ma_length: PositiveInt = 9
    long_ma_length: PositiveInt = 21
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAverageCrossoverDynamicRiskManagement(Strategy):
    """Reverse on one-hour dual-SMA crosses and apply fixed percentage exits.

    Signals are evaluated at each bar close. Exit thresholds are anchored to
    that same close, matching the source strategy's explicit price formulas.
    After a stop or profit exit, the strategy remains flat until a new cross.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). An opposite cross
    closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders.
    Stop/profit exits latch (cancel open orders, keep closing reduce-only)
    until flat with nothing pending; a position without armed exit prices is
    closed rather than held unprotected.
    """

    def __init__(
        self,
        config: DualMovingAverageCrossoverDynamicRiskManagementConfig,
    ) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.short_ma_length >= config.long_ma_length:
            raise ValueError("short_ma_length must be less than long_ma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ma = SimpleMovingAverage(int(config.short_ma_length))
        self._long_ma = SimpleMovingAverage(int(config.long_ma_length))
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._entry_price = 0.0
        self._stop_loss_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance_signal(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and self._exit_touched(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            is_long=is_long,
        ):
            self._exit_pending = True
            self._clear_exit_prices()
        if self._exit_pending:
            if self._latch_exit():
                self._advance_signal(close)
                return
            is_long = is_short = False

        signal = self._advance_signal(close)
        if signal == 0 or self._has_pending_orders():
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        """Enter and arm exits anchored to the signal close, as in the source."""
        if self._enter(side, price):
            self._arm_exit_prices(price, is_long=side == OrderSide.BUY)

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False


    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_signal(self, close: float) -> int:
        self._short_ma.update_raw(close)
        self._long_ma.update_raw(close)
        if not self._short_ma.initialized or not self._long_ma.initialized:
            return 0
        short = float(self._short_ma.value)
        long = float(self._long_ma.value)
        signal = 0
        if self._previous_short is not None and self._previous_long is not None:
            signal = _crossover_signal(
                self._previous_short,
                self._previous_long,
                short,
                long,
            )
        self._previous_short = short
        self._previous_long = long
        return signal

    def _arm_exit_prices(self, entry_price: float, *, is_long: bool) -> None:
        self._entry_price = entry_price
        self._stop_loss_price, self._take_profit_price = _exit_prices(
            entry_price,
            float(self.config.stop_loss_percent),
            float(self.config.take_profit_percent),
            is_long=is_long,
        )

    def _exit_touched(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._entry_price <= 0.0:
            # A position without armed exit prices is closed, not held unprotected.
            return True
        if is_long:
            return low <= self._stop_loss_price or high >= self._take_profit_price
        return high >= self._stop_loss_price or low <= self._take_profit_price

    def _clear_exit_prices(self) -> None:
        self._entry_price = 0.0
        self._stop_loss_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending_orders(self) -> bool:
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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _quantity(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_exit_prices()
