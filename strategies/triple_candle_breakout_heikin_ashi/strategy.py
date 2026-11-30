from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-candle-breakout-heikin-ashi"


@dataclass(frozen=True)
class BreakoutSignals:
    """Return all four source signals in their original evaluation order."""

    enter_long: bool = False
    exit_long: bool = False
    enter_short: bool = False
    exit_short: bool = False


class _TripleCandleSignalState:
    """Reproduce the recursive Heikin-Ashi and persistent Pine state."""

    def __init__(self, consecutive_candles: int) -> None:
        self.consecutive_candles = consecutive_candles
        self._colors: deque[int] = deque(maxlen=consecutive_candles)
        self._previous_ha_open: float | None = None
        self._previous_ha_close: float | None = None
        self._previous_ha_high: float | None = None
        self._previous_ha_low: float | None = None
        self._first_green_high: float | None = None
        self._first_red_low: float | None = None
        self._first_red_entry_low: float | None = None
        self._first_green_exit_high: float | None = None
        self._long_active = False
        self._short_active = False

    def update_raw(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
    ) -> BreakoutSignals:
        """Consume one completed bar and return the source signal flags."""
        ha_close = (open_ + high + low + close) / 4.0
        if self._previous_ha_open is None or self._previous_ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._previous_ha_open + self._previous_ha_close) / 2.0
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)
        color = 1 if ha_close > ha_open else -1 if ha_close < ha_open else 0

        prior_colors = tuple(self._colors)
        consecutive_red = (
            len(prior_colors) == self.consecutive_candles
            and all(value == -1 for value in prior_colors)
            and color == 1
        )
        if consecutive_red:
            self._first_green_high = ha_high
        enter_long = (
            self._first_green_high is not None
            and self._previous_ha_high == self._first_green_high
            and high > self._first_green_high
        )

        if enter_long:
            self._first_red_low = None
        elif color == -1 and self._first_red_low is None:
            self._first_red_low = ha_low
        if enter_long:
            self._long_active = True
        exit_long = (
            self._long_active
            and self._first_red_low is not None
            and low < self._first_red_low
        )
        if exit_long:
            self._long_active = False

        consecutive_green = (
            len(prior_colors) == self.consecutive_candles
            and all(value == 1 for value in prior_colors)
            and color == -1
        )
        if consecutive_green:
            self._first_red_entry_low = ha_low
        enter_short = (
            self._first_red_entry_low is not None
            and self._previous_ha_high is not None
            and self._previous_ha_low == self._first_red_entry_low
            and low < self._first_red_entry_low
        )

        if enter_short:
            self._first_green_exit_high = None
        elif color == 1 and self._first_green_exit_high is None:
            self._first_green_exit_high = ha_high
        if enter_short:
            self._short_active = True
        exit_short = (
            self._short_active
            and self._first_green_exit_high is not None
            and high > self._first_green_exit_high
        )
        if exit_short:
            self._short_active = False

        self._colors.append(color)
        self._previous_ha_open = ha_open
        self._previous_ha_close = ha_close
        self._previous_ha_high = ha_high
        self._previous_ha_low = ha_low
        return BreakoutSignals(enter_long, exit_long, enter_short, exit_short)

    def reset(self) -> None:
        """Clear every recursive price and persistent breakout level."""
        self.__init__(self.consecutive_candles)


class TripleCandleBreakoutHeikinAshiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ 489296 defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    consecutive_candles: PositiveInt = 3
    warmup_days: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7670952


class TripleCandleBreakoutHeikinAshi(Strategy):
    """Trade FMZ 489296 from completed daily bars and persistent levels.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed 1 BTC
    order maps to order_fraction 0.639246 of initial_capital 100000 at leverage 1
    (median BTC daily close 63924.6, 2026-05-22..2026-08-20). V3 adds a
    ``stop_loss_pct`` loss exit (not in the source) from the actual average entry
    (``avg_px_open``) on completed bars; it cancels open orders and latches reduce-only
    closes until flat with nothing pending. A position without a strategy record is
    closed. A reversal closes first and opens the new side only after
    ``on_position_closed`` proves the account flat with nothing pending (the source
    reversed in one order).
    """

    def __init__(self, config: TripleCandleBreakoutHeikinAshiConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_state = _TripleCandleSignalState(int(config.consecutive_candles))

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
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._update_signal_state(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if signals.enter_short:
            if not is_short:
                self._stage(OrderSide.SELL, close)
        elif signals.enter_long:
            if not is_long:
                self._stage(OrderSide.BUY, close)
        elif (signals.exit_long and is_long) or (signals.exit_short and is_short):
            self.close_all_positions(trade_id, reduce_only=True)

    def _update_signal_state(self, bar: Bar) -> BreakoutSignals:
        """Convert a completed Nautilus bar into the pure signal state."""
        return self.signal_state.update_raw(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        """Prevent overlapping orders while a previous action is unsettled."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
        self._exit_pending = False
        self._deferred_entry = None
