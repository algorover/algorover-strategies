from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PowerZoneDirection(Enum):
    """Represent a completed-bar PowerZone breakout direction."""

    LONG = "long"
    SHORT = "short"


@dataclass(frozen=True)
class PowerZoneBar:
    """Provide the OHLC values required by the source signal."""

    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class PowerZoneSignal:
    """Return the signal direction and the source-zone price bounds."""

    direction: PowerZoneDirection
    zone_high: float
    zone_low: float


def detect_powerzone(
    bars: list[PowerZoneBar],
    periods: int,
    threshold: float,
    use_wicks: bool,
) -> PowerZoneSignal | None:
    """Return the literal Pine signal from source, sequence, and breakout bars."""
    if periods < 1:
        raise ValueError("Periods must be at least one")
    if threshold < 0.0:
        raise ValueError("Threshold cannot be negative")
    if len(bars) != periods + 2:
        raise ValueError("Bars must contain one source, all sequence bars, and one breakout bar")

    source = bars[0]
    sequence = bars[1:-1]
    breakout = bars[-1]
    if source.close == 0.0:
        return None
    move_pct = abs((source.close - sequence[-1].close) / source.close) * 100.0
    if move_pct < threshold:
        return None

    if source.close < source.open and all(bar.close > bar.open for bar in sequence):
        zone_high = source.high if use_wicks else source.open
        if breakout.close > zone_high:
            return PowerZoneSignal(PowerZoneDirection.LONG, zone_high, source.low)

    if source.close > source.open and all(bar.close < bar.open for bar in sequence):
        zone_low = source.low if use_wicks else source.open
        if breakout.close < zone_low:
            return PowerZoneSignal(PowerZoneDirection.SHORT, source.high, zone_low)
    return None


def exit_prices(
    signal: PowerZoneSignal,
    entry_price: float,
    take_profit_factor: float,
    stop_loss_factor: float,
) -> tuple[float, float]:
    """Return stop-loss and take-profit prices in that order."""
    zone_height = signal.zone_high - signal.zone_low
    if zone_height <= 0.0:
        raise ValueError("The PowerZone high must be above its low")
    if signal.direction is PowerZoneDirection.LONG:
        return (
            signal.zone_low - zone_height * stop_loss_factor,
            entry_price + zone_height * take_profit_factor,
        )
    return (
        signal.zone_high + zone_height * stop_loss_factor,
        entry_price - zone_height * take_profit_factor,
    )


STRATEGY_SLUG = "powerzone-trading-strategy"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")


class PowerZoneTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the completed-bar migration of FMZ strategy 488909."""

    instrument_id: InstrumentId
    bar_type: BarType
    periods: PositiveInt = 5
    threshold: float = 0.0
    use_wicks: bool = False
    take_profit_factor: PositiveFloat = 1.5
    stop_loss_factor: PositiveFloat = 1.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class PowerZoneTradingStrategy(Strategy):
    """Trade PowerZone breakouts with the source fixed-price bracket exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The legacy fixed 1 BTC order maps to ``order_fraction``
    0.0639 at venue leverage 10 (1 x median daily BTCUSDT close 63,939.3 over the
    benchmark window / (100,000 x 10)). The source bracket take-profit and zone stop-loss
    are reduce-only venue orders fixed at entry and are the loss exit. A position
    without a live reduce-only stop order (for example after a restart that lost the
    bracket) cannot rebuild the zone-based stop, so it is closed reduce-only through a
    latch (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, unprotected-position exit
    latch.
    """

    def __init__(self, config: PowerZoneTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.threshold < 0.0:
            raise ValueError("Threshold cannot be negative")
        if config.stop_loss_factor < 0.1:
            raise ValueError("stop_loss_factor must be at least 0.1")
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.bars: deque[PowerZoneBar] = deque(maxlen=config.periods + 2)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._append_bar(bar)
        in_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and not self._protected()):
            if self._latch_exit(in_position):
                return
            in_position = False
        if len(self.bars) < self.config.periods + 2:
            return
        if in_position or self._has_pending():
            return

        signal = detect_powerzone(
            list(self.bars),
            self.config.periods,
            self.config.threshold,
            self.config.use_wicks,
        )
        if signal is not None:
            self._submit_bracket(signal, bar.close.as_double())

    def _protected(self) -> bool:
        """Return whether a reduce-only stop order still guards the open position."""
        orders = list(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
        ) + list(
            self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id),
        )
        return any(
            order.is_reduce_only and order.order_type == OrderType.STOP_MARKET for order in orders
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _append_bar(self, bar: Bar) -> None:
        self.bars.append(
            PowerZoneBar(
                open=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
            )
        )

    def _submit_bracket(self, signal: PowerZoneSignal, entry_price: float) -> None:
        assert self.instrument is not None
        stop_loss, take_profit = exit_prices(
            signal,
            entry_price,
            self.config.take_profit_factor,
            self.config.stop_loss_factor,
        )
        try:
            stop_price = self.instrument.make_price(stop_loss)
            target_price = self.instrument.make_price(take_profit)
        except ValueError as exc:
            self.log.warning(f"Unable to create the bracket: {exc}")
            return
        quantity = self._qty(entry_price)
        if quantity is None:
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=(
                OrderSide.BUY
                if signal.direction is PowerZoneDirection.LONG
                else OrderSide.SELL
            ),
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_price=target_price,
            sl_trigger_price=stop_price,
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.bars.clear()
