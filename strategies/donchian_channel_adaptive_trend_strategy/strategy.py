from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Sequence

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


@dataclass(frozen=True)
class ChannelLevels:
    high: float
    low: float
    center: float
    long_target: float
    short_target: float


def calculate_channel_levels(
    highs: Sequence[float],
    lows: Sequence[float],
    take_profit_percent: float,
) -> ChannelLevels:
    """Return the channel and percentage targets for one completed window."""
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and have equal lengths")
    channel_high = max(highs)
    channel_low = min(lows)
    return ChannelLevels(
        high=channel_high,
        low=channel_low,
        center=(channel_high + channel_low) / 2.0,
        long_target=channel_high * (100.0 + take_profit_percent) / 100.0,
        short_target=channel_low * (100.0 - take_profit_percent) / 100.0,
    )


def select_entry_side(
    *,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    levels: ChannelLevels,
    allow_long: bool,
    allow_short: bool,
) -> OrderSide | None:
    """Resolve stop-entry hits when only completed OHLC bars are available."""
    long_hit = allow_long and bar_high >= levels.high
    short_hit = allow_short and bar_low <= levels.low
    if long_hit and short_hit:
        if bar_open >= levels.high:
            return OrderSide.BUY
        if bar_open <= levels.low:
            return OrderSide.SELL
        return OrderSide.BUY if bar_close >= bar_open else OrderSide.SELL
    if long_hit:
        return OrderSide.BUY
    if short_hit:
        return OrderSide.SELL
    return None


def exit_hit(*, is_long: bool, bar_high: float, bar_low: float, levels: ChannelLevels) -> bool:
    """Evaluate the source midline stop and channel-percentage target."""
    if is_long:
        return bar_low <= levels.center or bar_high >= levels.long_target
    return bar_high >= levels.center or bar_low <= levels.short_target


STRATEGY_SLUG = "donchian-channel-adaptive-trend-strategy"


class DonchianChannelAdaptiveTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 50
    take_profit_percent: PositiveFloat = 10.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 75
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DonchianChannelAdaptiveTrendStrategy(Strategy):
    """Daily Donchian stop breakout with a midline stop and percentage target.

    The FMZ strategy arms entries after price spans the channel center while flat.
    Entry and exit levels calculated on a completed bar apply to the following bar.
    When one OHLC bar spans both entry rails, candle direction resolves the missing
    intrabar order, while gap opens beyond a rail take priority.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, only while flat with no pending orders (the source
    ``lot_size_percent`` 100 maps to ``order_fraction`` 1.0 at leverage 1). The midline
    stop and percentage target are the risk exit: they cancel open orders and close
    reduce-only, then latch (keep closing) until the position is actually flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces
    ``lot_size_percent``) and exit latch.
    """

    def __init__(self, config: DonchianChannelAdaptiveTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.channel_length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._armed = False
        self._exit_pending = False
        self._deferred_entry = None  # never set (entries only when flat); cleared by the exit latch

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
            self._append(data)
            levels = self._levels()
            if levels is not None:
                low = data.low.as_double()
                high = data.high.as_double()
                self._armed = self._armed or low <= levels.center <= high

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        active_levels = self._levels()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        submitted = False
        latched = False
        if self._exit_pending:
            latched = self._latch_exit(is_long or is_short)
            if not latched:
                is_long = is_short = False

        if latched:
            self._armed = False
            submitted = True
        elif is_long or is_short:
            self._armed = False
            if active_levels is not None and exit_hit(
                is_long=is_long,
                bar_high=high,
                bar_low=low,
                levels=active_levels,
            ):
                self._latch_exit(True)
                submitted = True
        elif active_levels is not None and self._armed and not self._has_pending():
            side = select_entry_side(
                bar_open=bar.open.as_double(),
                bar_high=high,
                bar_low=low,
                bar_close=bar.close.as_double(),
                levels=active_levels,
                allow_long=self.config.allow_long,
                allow_short=self.config.allow_short,
            )
            if side is not None:
                self._enter(side, bar.close.as_double())
                self._armed = False
                submitted = True

        self._append(bar)
        current_levels = self._levels()
        if not submitted and not is_long and not is_short and current_levels is not None:
            self._armed = self._armed or low <= current_levels.center <= high

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _levels(self) -> ChannelLevels | None:
        length = int(self.config.channel_length)
        if len(self._highs) < length:
            return None
        return calculate_channel_levels(
            list(self._highs),
            list(self._lows),
            float(self.config.take_profit_percent),
        )

    def _append(self, bar: Bar) -> None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._armed = False
        self._exit_pending = False
