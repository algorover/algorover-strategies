from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "hma-triple-tf-slope-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _weighted_moving_average(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def _hull_moving_average(values: list[float], period: int) -> float | None:
    if period < 1:
        return None
    half_length = max(1, period // 2)
    root_length = max(1, math.floor(math.sqrt(period) + 0.5))
    if len(values) < period + root_length - 1:
        return None
    synthetic: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        prefix = values[:end]
        half = _weighted_moving_average(prefix, half_length)
        full = _weighted_moving_average(prefix, period)
        if half is None or full is None:
            return None
        synthetic.append(2.0 * half - full)
    return _weighted_moving_average(synthetic, root_length)


class _HmaSlopeTracker:
    def __init__(self, period: int, *, capacity: int = 128) -> None:
        self.period = period
        self._opens: deque[float] = deque(maxlen=capacity)
        self._prev_hma: float | None = None
        self.rising: bool | None = None

    def update(self, open_px: float) -> None:
        self._opens.append(open_px)
        hma = _hull_moving_average(list(self._opens), self.period)
        if hma is None:
            return
        if self._prev_hma is not None:
            self.rising = hma > self._prev_hma
        self._prev_hma = hma


class HmaTripleTfSlopeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf1_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    htf2_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    hma_period: PositiveInt = 6
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class HmaTripleTfSlopeFlip(Strategy):
    """Triple-timeframe HMA slope alignment long-short flip.

    FMZ index 5484 (Cross-Timeframe-Hull-Moving-Average-Buy-Sell-Strategy.md).
    Long when daily, 1h and 4h HMA(open) all rise versus the prior sample; short
    when all three fall. Pine Resolution2=60 → ``1-HOUR``; Resolution3=240 →
    ``4-HOUR``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. An opposite signal
    closes the open position reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. The added ``stop_loss_pct`` (not in the source) closes
    when a completed daily bar breaches that distance from the actual average entry (so
    it also covers a restart); a net position without a strategy position record is
    closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: HmaTripleTfSlopeFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf1_bar_type = _derive_bar_type(config.instrument_id, config.htf1_bar_spec)
        self.htf2_bar_type = _derive_bar_type(config.instrument_id, config.htf2_bar_spec)
        period = int(config.hma_period)
        self._daily = _HmaSlopeTracker(period)
        self._htf1 = _HmaSlopeTracker(period)
        self._htf2 = _HmaSlopeTracker(period)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        self._feed_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        signals = self._feed_bar(bar, trade=True)
        if bar.bar_type != self.signal_bar_type:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()

        if signals["long"] and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["short"] and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _feed_bar(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        if bar.bar_type == self.signal_bar_type:
            self._daily.update(open_px)
            if not trade:
                return None
        elif bar.bar_type == self.htf1_bar_type:
            self._htf1.update(open_px)
            return None
        elif bar.bar_type == self.htf2_bar_type:
            self._htf2.update(open_px)
            return None
        else:
            return None

        if (
            self._daily.rising is None
            or self._htf1.rising is None
            or self._htf2.rising is None
        ):
            return None

        all_up = self._daily.rising and self._htf1.rising and self._htf2.rising
        all_down = not self._daily.rising and not self._htf1.rising and not self._htf2.rising
        return {"long": all_up, "short": all_down}

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        return self._feed_bar(bar, trade=trade)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.unsubscribe_bars(bar_type)
