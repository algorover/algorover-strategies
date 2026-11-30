from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-bollinger-bands-short-term-strategy"


PositionDirection = Literal[-1, 0, 1]


class PineEma:
    """Calculate Pine v3 EMA values with first-value seeding."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class RsiVwmaBands:
    """Calculate the source VWMA center and population-deviation RSI bands."""

    def __init__(self, length: int, multiplier: float, center_ratio: float) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        if not 0.0 <= center_ratio <= 1.0:
            raise ValueError("center_ratio must be between zero and one")
        self.length = length
        self.multiplier = multiplier
        self.center_ratio = center_ratio
        self._values: deque[float] = deque(maxlen=length)
        self._weighted_ema = PineEma(length)
        self._volume_ema = PineEma(length)
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return self.upper is not None and self.lower is not None

    def update(self, rsi: float, volume: float) -> None:
        self._values.append(rsi)
        weighted = self._weighted_ema.update(rsi * volume)
        smoothed_volume = self._volume_ema.update(volume)
        if len(self._values) < self.length or smoothed_volume == 0.0:
            return
        vwma = weighted / smoothed_volume
        center = vwma * self.center_ratio + 50.0 * (1.0 - self.center_ratio)
        deviation = sqrt(
            sum((value - sum(self._values) / self.length) ** 2 for value in self._values)
            / self.length,
        )
        offset = deviation * self.multiplier
        self.upper = center + offset
        self.lower = center - offset

    def reset(self) -> None:
        self._values.clear()
        self._weighted_ema.reset()
        self._volume_ema.reset()
        self.upper = None
        self.lower = None


def evaluate_signal(
    *,
    previous_rsi: float,
    rsi: float,
    previous_lower: float,
    lower: float,
    previous_upper: float,
    upper: float,
    source_direction: PositionDirection,
    long_entry_price: float | None,
    close: float,
    stop_loss_factor: float,
) -> tuple[PositionDirection, PositionDirection, float | None]:
    """Return the order target, source state, and remembered long entry price."""
    long_cross = rsi > lower and previous_rsi <= previous_lower
    short_cross = rsi < upper and previous_rsi >= previous_upper
    next_direction = source_direction
    next_long_entry = long_entry_price
    target: PositionDirection = 0

    if long_cross:
        if source_direction != 1:
            next_long_entry = close
        next_direction = 1
        target = 1
    if short_cross:
        next_direction = -1
        target = -1
    if (
        next_direction == 1
        and next_long_entry is not None
        and close < next_long_entry * stop_loss_factor
    ):
        next_direction = -1
        target = -1
    return target, next_direction, next_long_entry


class RsiBollingerBandsShortTermStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the daily FMZ RSI and VWMA-band reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    bb_length: PositiveInt = 25
    band_multiplier: PositiveFloat = 2.0
    stop_loss_factor: PositiveFloat = 0.94
    center_ratio: PositiveFloat = 0.6
    warmup_days: PositiveInt = 40
    trade_start_ns: PositiveInt = 1
    short_stop_loss_pct: PositiveFloat = 6.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class RsiBollingerBandsShortTermStrategy(Strategy):
    """Reverse on RSI-band crosses and apply the source long-only stop loss.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1 BTC ``trade_size``); entries wait while orders are pending. A reversal (including the
    source long stop, which reverses short) closes reduce-only first and opens the new
    side only in ``on_position_closed`` once flat with nothing pending (the port reversed
    with one netting order). The source has no short loss exit, so ``short_stop_loss_pct``
    closes a short when a completed bar high breaches that distance above the actual
    average entry. After a restart the source state is rebuilt from the actual position
    (long stop from ``avg_px_open``); a net position without a strategy position record is
    closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: RsiBollingerBandsShortTermStrategyConfig) -> None:
        super().__init__(config)
        if config.stop_loss_factor >= 1.0:
            raise ValueError("stop_loss_factor must be less than one")
        if config.center_ratio > 1.0:
            raise ValueError("center_ratio must not exceed one")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.short_stop_loss_pct < 100:
            raise ValueError("short_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self.bands = RsiVwmaBands(config.bb_length, config.band_multiplier, config.center_ratio)
        self._previous_rsi: float | None = None
        self._previous_lower: float | None = None
        self._previous_upper: float | None = None
        self._source_direction: PositionDirection = 0
        self._long_entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        if not self.rsi.initialized:
            return
        rsi = self.rsi.value * 100.0
        self.bands.update(rsi, bar.volume.as_double())
        if not self.bands.initialized:
            return

        assert self.bands.lower is not None
        assert self.bands.upper is not None
        if allow_orders and self._risk_exit_in_progress(bar):
            allow_orders = False
        if allow_orders and self._previous_values() is not None:
            previous_rsi, previous_lower, previous_upper = self._previous_values()  # type: ignore[misc]
            target, self._source_direction, self._long_entry_price = evaluate_signal(
                previous_rsi=previous_rsi,
                rsi=rsi,
                previous_lower=previous_lower,
                lower=self.bands.lower,
                previous_upper=previous_upper,
                upper=self.bands.upper,
                source_direction=self._source_direction,
                long_entry_price=self._long_entry_price,
                close=close,
                stop_loss_factor=self.config.stop_loss_factor,
            )
            self._submit_target(target, close)

        # Retain completed indicator values for Pine crossover comparisons.
        self._previous_rsi = rsi
        self._previous_lower = self.bands.lower
        self._previous_upper = self.bands.upper

    def _previous_values(self) -> tuple[float, float, float] | None:
        """Return prior RSI, lower band, and upper band when all are ready."""
        values = (self._previous_rsi, self._previous_lower, self._previous_upper)
        if any(value is None for value in values):
            return None
        return values  # type: ignore[return-value]

    def _current_direction(self) -> PositionDirection:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _risk_exit_in_progress(self, bar: Bar) -> bool:
        """Run the short stop, restart rebuild and exit latch; True while no entry may be placed."""
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        current = self._current_direction()
        risk_hit = False
        if current != 0:
            entry = self._average_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold it.
                risk_hit = True
            elif self._source_direction != current:
                # Restart without source state: rebuild it from the actual position.
                self._source_direction = current
                self._long_entry_price = entry if current == 1 else self._long_entry_price
            if not risk_hit and current == -1:
                pct = float(self.config.short_stop_loss_pct)
                risk_hit = bar.high.as_double() * 100.0 >= entry * (100.0 + pct)
        if self._exit_pending or risk_hit:
            return self._latch_exit(current != 0)
        return False

    def _submit_target(self, target: PositionDirection, close: float) -> None:
        """Open when flat, or close first to reverse, preserving source pyramiding zero."""
        current = self._current_direction()
        if target == 0 or target == current or self._has_pending():
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if current == 0:
            self._enter(side, close)
        else:
            self._flip(side, close)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._source_direction = 0
        self._long_entry_price = None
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.bands.reset()
        self._previous_rsi = None
        self._previous_lower = None
        self._previous_upper = None
        self._source_direction = 0
        self._long_entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
