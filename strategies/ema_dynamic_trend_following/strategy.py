from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-dynamic-trend-following"


class PineEma:
    """Reproduce Pine ``ta.ema`` with first-value seeding and recursion."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Return the current EMA after accepting one non-missing input."""
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class RollingExtreme:
    """Track a Pine-style rolling maximum or minimum over available bars."""

    def __init__(self, period: int, *, maximum: bool) -> None:
        self.period = period
        self.maximum = maximum
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        return max(self._values) if self.maximum else min(self._values)

    def reset(self) -> None:
        self._values.clear()


def crossed_above(current_left: float, current_right: float, previous: tuple[float, float] | None) -> bool:
    """Return Pine crossover semantics for the current and previous pair."""
    return previous is not None and current_left > current_right and previous[0] <= previous[1]


def crossed_below(current_left: float, current_right: float, previous: tuple[float, float] | None) -> bool:
    """Return Pine crossunder semantics for the current and previous pair."""
    return previous is not None and current_left < current_right and previous[0] >= previous[1]


class EmaDynamicTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ EMA dynamic trend-following strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    highest_length: PositiveInt = 60
    highest_sell_length: PositiveInt = 60
    lowest_length: PositiveInt = 30
    sell_line_length: PositiveInt = 55
    channel_atr_factor: PositiveFloat = 2.382
    sell_atr_factor: PositiveFloat = 5.618
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.188139
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.23


class EmaDynamicTrendFollowing(Strategy):
    """Reverse between long and short positions on the source channel signals.

    The source uses daily external bars, evaluates signals at bar close, and
    keeps the current position until an opposite signal reverses it. The source
    defines no separate stop-loss or take-profit order.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The V3 migration adds a ``stop_loss_pct`` stop from the actual average
    entry price (``avg_px_open``) checked on completed bars (so a position found after a
    restart is protected without stored state); a hit cancels open orders and latches
    reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces fixed trade_size 1),
    close-then-open reversal, percent stop from the actual fill and exit latch.
    """

    def __init__(self, config: EmaDynamicTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct <= 99.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_length)
        self._highest = RollingExtreme(config.highest_length, maximum=True)
        self._sell_highest = RollingExtreme(config.highest_sell_length, maximum=True)
        self._lowest = RollingExtreme(config.lowest_length, maximum=False)
        self._channel_ema = PineEma(14)
        self._sell_ema = PineEma(config.sell_line_length)
        self._previous_highest: float | None = None
        self._previous_lowest: float | None = None
        self._previous_sell_highest: float | None = None
        self._previous_buy_pair: tuple[float, float] | None = None
        self._previous_sell_pair: tuple[float, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy, sell = self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if buy and not is_long:
            side = OrderSide.BUY
        elif sell and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        """Update all bar-close recurrences and return ``(buy, sell)``."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        highest = self._highest.update(high)
        sell_highest = self._sell_highest.update(high)
        lowest = self._lowest.update(low)

        channel_mid = None
        if self._previous_highest is not None and self._previous_lowest is not None:
            channel_mid = self._channel_ema.update(
                (self._previous_highest + self._previous_lowest) / 2.0,
            )
        sell_line = None
        if self._previous_sell_highest is not None and self.atr.initialized:
            sell_line = self._sell_ema.update(
                self._previous_sell_highest + self.atr.value * self.config.sell_atr_factor,
            )

        buy = False
        sell = False
        if channel_mid is not None and highest is not None and lowest is not None and self.atr.initialized:
            offset = self.atr.value * self.config.channel_atr_factor
            ema_highest = channel_mid + offset
            ema_lowest = channel_mid - offset
            buy_pair = (ema_lowest, lowest)
            sell_pair = (ema_highest, highest)
            buy = crossed_above(ema_lowest, lowest, self._previous_buy_pair) and close < channel_mid
            sell = crossed_below(ema_highest, highest, self._previous_sell_pair) and close > channel_mid
            self._previous_buy_pair = buy_pair
            self._previous_sell_pair = sell_pair
        if sell_line is not None and high >= sell_line:
            sell = True

        self._previous_highest = highest
        self._previous_lowest = lowest
        self._previous_sell_highest = sell_highest
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.atr.reset()
        self._highest.reset()
        self._sell_highest.reset()
        self._lowest.reset()
        self._channel_ema.reset()
        self._sell_ema.reset()
        self._previous_highest = None
        self._previous_lowest = None
        self._previous_sell_highest = None
        self._previous_buy_pair = None
        self._previous_sell_pair = None
        self._exit_pending = False
        self._deferred_entry = None
