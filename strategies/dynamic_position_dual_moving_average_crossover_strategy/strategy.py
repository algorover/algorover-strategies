from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-position-dual-moving-average-crossover-strategy"


def stop_hit(avg_entry_price: float | None, high: float, low: float, stop_loss_pct: float,
             *, is_long: bool) -> bool:
    """Percent stop from the actual average fill, compared scaled by 100; unknown entry fails closed."""
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicPositionDualMovingAverageCrossoverStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 9
    long_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00014


def evaluate_target_side(
    *,
    position_side: int,
    buy_signal: bool,
    sell_signal: bool,
    open_price: float,
    long_average: float,
) -> OrderSide | None:
    """Return the requested side, or ``None`` when the source takes no action."""
    if position_side < 0:
        if buy_signal or open_price > long_average:
            return OrderSide.BUY
        return None
    if position_side > 0:
        if open_price < long_average or sell_signal:
            return OrderSide.SELL
        return None
    if buy_signal:
        return OrderSide.BUY
    return None


class DynamicPositionDualMovingAverageCrossoverStrategy(Strategy):
    """Trade the executable FMZ dual-SMA lifecycle on two-hour bars.

    The Pine source opens a flat position only on a bullish crossover. Once
    invested, it flips long to short when the bar open is below the current
    long SMA or on a bearish crossover. It flips short to long on a bullish
    crossover or when the bar open is above the current long SMA.

    Managed runtime (Strategy Refactor V3): the legacy 10 quote-unit cash order
    maps to ``order_fraction`` = 10 / (initial_capital x leverage) through the
    shared ``capital_fraction_decision`` with the Runtime exposure snapshot. A
    flip closes reduce-only first and opens the new side only from
    ``on_position_closed`` once flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) is checked on completed bars
    against the actual average fill and latches a reduce-only exit until flat.
    """

    def __init__(
        self,
        config: DynamicPositionDualMovingAverageCrossoverStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short = SimpleMovingAverage(int(config.short_length))
        self._long = SimpleMovingAverage(int(config.long_length))
        self._previous_short: float | None = None
        self._previous_long: float | None = None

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
            self._advance(data, generate_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy_signal, sell_signal, long_average = self._advance(
            bar,
            generate_signal=True,
        )
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if long_average is None or self._has_pending():
            return

        position_side = 1 if is_long else -1 if is_short else 0
        target_side = evaluate_target_side(
            position_side=position_side,
            buy_signal=buy_signal,
            sell_signal=sell_signal,
            open_price=bar.open.as_double(),
            long_average=long_average,
        )
        if target_side is None:
            return

        if position_side != 0:
            # Close the old side first; open only once actually flat.
            self._deferred_entry = (target_side, bar.close.as_double())
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(target_side, bar.close.as_double())

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_hit(avg, bar.high.as_double(), bar.low.as_double(),
                        float(self.config.stop_loss_pct), is_long=is_long)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def _advance(
        self,
        bar: Bar,
        *,
        generate_signal: bool,
    ) -> tuple[bool, bool, float | None]:
        """Advance both SMAs and return ``(cross_up, cross_down, long_sma)``."""
        previous_short = self._previous_short
        previous_long = self._previous_long
        close = bar.close.as_double()
        self._short.update_raw(close)
        self._long.update_raw(close)

        if not self._short.initialized or not self._long.initialized:
            return False, False, None

        short_average = float(self._short.value)
        long_average = float(self._long.value)
        buy_signal = False
        sell_signal = False
        if generate_signal and previous_short is not None and previous_long is not None:
            buy_signal = previous_short <= previous_long and short_average > long_average
            sell_signal = previous_short >= previous_long and short_average < long_average
        self._previous_short = short_average
        self._previous_long = long_average
        return buy_signal, sell_signal, long_average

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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._short.reset()
        self._long.reset()
        self._previous_short = None
        self._previous_long = None
