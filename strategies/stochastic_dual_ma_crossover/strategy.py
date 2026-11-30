from __future__ import annotations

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


def _crossed_over(previous_k: float, previous_d: float, k: float, d: float) -> bool:
    return previous_k <= previous_d and k > d


def _crossed_under(previous_k: float, previous_d: float, k: float, d: float) -> bool:
    return previous_k >= previous_d and k < d


def _signal_action(
    previous_k: float,
    previous_d: float,
    k: float,
    d: float,
    position: int,
    oversold: float = 20.0,
    overbought: float = 80.0,
) -> str | None:
    """Return the Pine action for a completed K/D pair and current position."""
    if _crossed_over(previous_k, previous_d, k, d):
        if k < oversold:
            return "long"
        if position < 0 and k >= oversold:
            return "flat"
    if _crossed_under(previous_k, previous_d, k, d):
        if k > overbought:
            return "short"
        if position > 0 and k <= overbought:
            return "flat"
    return None


def _protective_exit_hit(
    position: int,
    entry_price: float,
    high: float,
    low: float,
    tick_size: float,
    stop_loss_ticks: int,
    take_profit_ticks: int,
) -> bool:
    """Evaluate fixed tick exits from a bar's full high-low range."""
    stop_distance = stop_loss_ticks * tick_size
    target_distance = take_profit_ticks * tick_size
    if position > 0:
        return low <= entry_price - stop_distance or high >= entry_price + target_distance
    if position < 0:
        return high >= entry_price + stop_distance or low <= entry_price - target_distance
    return False


class _StochasticKd:
    """Pine-compatible Stochastic(14) followed by SMA(3) and SMA(3)."""

    def __init__(self, length: int, smooth_k: int, smooth_d: int) -> None:
        self._length = length
        self._bars: deque[tuple[float, float, float]] = deque(maxlen=length)
        self._raw_values: deque[float] = deque(maxlen=smooth_k)
        self._k_values: deque[float] = deque(maxlen=smooth_d)

    def update(self, high: float, low: float, close: float) -> tuple[float, float] | None:
        self._bars.append((high, low, close))
        if len(self._bars) < self._length:
            return None
        highest = max(item[0] for item in self._bars)
        lowest = min(item[1] for item in self._bars)
        raw = 0.0 if highest <= lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_values.append(raw)
        if len(self._raw_values) < self._raw_values.maxlen:
            return None
        k = sum(self._raw_values) / len(self._raw_values)
        self._k_values.append(k)
        if len(self._k_values) < self._k_values.maxlen:
            return None
        return k, sum(self._k_values) / len(self._k_values)

    def reset(self) -> None:
        self._bars.clear()
        self._raw_values.clear()
        self._k_values.clear()


STRATEGY_SLUG = "stochastic-dual-ma-crossover"


class StochasticDualMaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    stop_loss_ticks: PositiveInt = 60
    take_profit_ticks: PositiveInt = 120
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochasticDualMaCrossover(Strategy):
    """Four-hour stochastic K/D crossover with fixed tick protection.

    The source enters long on an oversold K cross above D and short on an
    overbought K cross below D. Other opposite crosses close the active side.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite entry closes reduce-only first
    and opens only after ``on_position_closed`` proves the account flat with nothing
    pending. The source tick stop/target is anchored to the actual average fill read
    from the cache every bar (restart-safe); a net position without a strategy position
    record is closed. A protective hit cancels orders and latches reduce-only closes
    until flat with nothing pending.
    """

    def __init__(self, config: StochasticDualMaCrossoverConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._indicator = _StochasticKd(
            int(config.stochastic_length),
            int(config.smooth_k),
            int(config.smooth_d),
        )
        self._previous_kd: tuple[float, float] | None = None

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
            self._advance_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        previous_kd = self._previous_kd
        kd = self._advance_indicator(bar)
        current_position = self._position_side()
        close = bar.close.as_double()
        protective = current_position != 0 and self._protection_hit(
            current_position, bar.high.as_double(), bar.low.as_double(),
        )
        if self._exit_pending or protective:
            if self._latch_exit(current_position != 0):
                return
            current_position = 0
        if self._has_pending() or kd is None or previous_kd is None:
            return
        previous_k, previous_d = previous_kd
        action = _signal_action(
            previous_k,
            previous_d,
            kd[0],
            kd[1],
            current_position,
            float(self.config.oversold),
            float(self.config.overbought),
        )
        if action == "flat":
            if current_position != 0:
                self._close_position()
        elif action == "long" and current_position <= 0:
            self._open_or_reverse(OrderSide.BUY, close, current_position)
        elif action == "short" and current_position >= 0:
            self._open_or_reverse(OrderSide.SELL, close, current_position)

    def _open_or_reverse(self, side: OrderSide, close: float, current_position: int) -> None:
        if current_position != 0:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._close_position()
            return
        self._enter(side, close)

    def _protection_hit(self, position: int, high: float, low: float) -> bool:
        """Source tick stop/target from the actual average fill; restart-safe."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return _protective_exit_hit(
            position,
            entry,
            high,
            low,
            self.instrument.price_increment.as_double(),
            int(self.config.stop_loss_ticks),
            int(self.config.take_profit_ticks),
        )

    def _advance_indicator(self, bar: Bar) -> tuple[float, float] | None:
        kd = self._indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if kd is None:
            return None
        self._previous_kd = kd
        return kd

    def _position_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _close_position(self) -> None:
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._indicator.reset()
        self._previous_kd = None
        self._exit_pending = False
        self._deferred_entry = None
