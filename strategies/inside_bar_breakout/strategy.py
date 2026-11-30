from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import NamedTuple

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "inside-bar-breakout"


class Candle(NamedTuple):
    """Minimal OHLC structure used by the deterministic signal helper."""

    open: float
    high: float
    low: float
    close: float


def breakout_side(two_bars_ago: Candle, previous: Candle, current: Candle) -> OrderSide | None:
    """Return the FMZ breakout direction, or ``None`` when no entry is present."""

    inside = previous.high < two_bars_ago.high and previous.low > two_bars_ago.low
    outside = previous.high > two_bars_ago.high and previous.low < two_bars_ago.low
    if not (inside or outside):
        return None
    if current.close > current.open and current.high > previous.high:
        return OrderSide.BUY
    if current.close < current.open and current.low < previous.low:
        return OrderSide.SELL
    return None


class InsideBarBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    target_profit_percent: PositiveFloat = 3.0
    stop_loss_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class InsideBarBreakout(Strategy):
    """Inside/outside-bar directional breakout with percentage risk exits.

    FMZ 442825 evaluates a pattern on the previous bar, then uses the current
    candle direction and range breakout to submit a stop entry at that candle's
    close. A market order submitted from ``on_bar`` receives the equivalent
    next-bar execution in the bar-based engine. Exit distances follow the FMZ
    script and are recalculated from each current close relative to entry.

    Managed runtime contract (V3): openings are sized only by the shared
    capital-fraction decision with the Runtime exposure snapshot. An opposite
    breakout closes reduce-only first and opens the new side in
    ``on_position_closed`` once flat with no pending orders (dropped at the next
    bar). The source stop/target, measured from the actual average entry price,
    is kept as the loss exit; a hit cancels orders and latches reduce-only
    closes until actually flat with nothing pending, with no entry on that path.
    A net position without a strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal and exit latch.
    """

    def __init__(self, config: InsideBarBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[Candle] = deque(maxlen=2)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._bars.append(self._candle(data))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        current = self._candle(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        has_position = is_long or is_short

        exit_hit = False
        if has_position:
            entry_price = self._entry_price()
            if entry_price is None or entry_price <= 0.0:
                exit_hit = True  # no strategy position record: close rather than hold unprotected
            else:
                exit_long, exit_short = self._exit_flags(current, entry_price)
                exit_hit = (is_long and exit_long) or (is_short and exit_short)
        if self._exit_pending or exit_hit:
            if self._latch_exit(has_position):
                self._bars.append(current)
                return
            is_long = is_short = has_position = False

        side = None
        if len(self._bars) == 2:
            side = breakout_side(self._bars[0], self._bars[1], current)

        if side is not None and not self._has_pending():
            same_direction = (side == OrderSide.BUY and is_long) or (
                side == OrderSide.SELL and is_short
            )
            if not same_direction:
                if has_position:
                    # Close the opposite position first; open only once actually flat.
                    self._deferred_entry = (side, current.close)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                else:
                    self._enter(side, current.close)

        self._bars.append(current)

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

    def _exit_flags(self, current: Candle, entry_price: float) -> tuple[bool, bool]:
        """Return long and short exit flags; stop wins an ambiguous same-bar hit."""

        profit_distance = current.close * float(self.config.target_profit_percent) / 100.0
        loss_distance = current.close * float(self.config.stop_loss_percent) / 100.0
        long_stop = entry_price - loss_distance
        long_profit = entry_price + profit_distance
        short_stop = entry_price + loss_distance
        short_profit = entry_price - profit_distance
        exit_long = current.low <= long_stop or current.high >= long_profit
        exit_short = current.high >= short_stop or current.low <= short_profit
        return exit_long, exit_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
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

    @staticmethod
    def _candle(bar: Bar) -> Candle:
        return Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._exit_pending = False
        self._deferred_entry = None
