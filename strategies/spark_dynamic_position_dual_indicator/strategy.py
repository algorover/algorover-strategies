from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "spark-dynamic-position-dual-indicator"


@dataclass(frozen=True)
class TrendFlowState:
    """Store the recursive bands and direction returned by one Pine trendFlow call."""

    upper_support: float
    lower_resistance: float
    direction: int
    previous_close: float


def update_trend_flow(
    close: float,
    high: float,
    low: float,
    atr_value: float,
    multiplier: float,
    previous: TrendFlowState | None,
) -> TrendFlowState:
    """Return the next recursive trendFlow state using Pine's ordered conditions."""
    midpoint = (high + low) / 2.0
    upper_support = midpoint - multiplier * atr_value
    lower_resistance = midpoint + multiplier * atr_value
    previous_upper = previous.upper_support if previous is not None else 0.0
    previous_lower = previous.lower_resistance if previous is not None else 0.0
    previous_close = previous.previous_close if previous is not None else close
    previous_direction = previous.direction if previous is not None else 1

    if close > previous_upper and previous_close > previous_upper:
        upper_support = max(upper_support, previous_upper)
    if close < previous_lower and previous_close < previous_lower:
        lower_resistance = min(lower_resistance, previous_lower)

    if close > previous_lower:
        direction = 1
    elif close < previous_upper:
        direction = -1
    else:
        direction = previous_direction
    return TrendFlowState(upper_support, lower_resistance, direction, close)


def bars_since_reference(
    previous_count: int | None,
    reference_condition: bool,
) -> int | None:
    """Reproduce Pine barssince, including its undefined state before the first match."""
    if reference_condition:
        return 0
    return None if previous_count is None else previous_count + 1


def entry_signals(
    directions: tuple[int, int, int, int],
    rsi_value: float,
    rsi_oversold: float,
    rsi_overbought: float,
    trading_direction: str,
    min_bars_enabled: bool,
    bars_since: int | None,
    min_bars_between_trades: int,
) -> tuple[bool, bool]:
    """Return the source-equivalent net long and short entry requests."""
    gate_open = not min_bars_enabled or (
        bars_since is not None and bars_since >= min_bars_between_trades
    )
    allow_long = trading_direction in ("Long", "Both")
    allow_short = trading_direction in ("Short", "Both")
    all_long = all(direction == 1 for direction in directions)
    all_short = all(direction == -1 for direction in directions)
    long_signal = allow_long and gate_open and (all_long or rsi_value < rsi_oversold)
    short_signal = allow_short and gate_open and (all_short or rsi_value > rsi_overbought)
    return long_signal, short_signal


def exit_levels(
    close: float,
    is_long: bool,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> tuple[float, float]:
    """Return the limit and stop prices submitted from the signal bar close."""
    if is_long:
        return close * (1.0 + take_profit_pct / 100.0), close * (1.0 - stop_loss_pct / 100.0)
    return close * (1.0 - take_profit_pct / 100.0), close * (1.0 + stop_loss_pct / 100.0)


def exit_was_hit(high: float, low: float, is_long: bool, target: float, stop: float) -> bool:
    """Return whether a bar touched either active source exit level."""
    if is_long:
        return high >= target or low <= stop
    return low <= target or high >= stop


class SparkDynamicPositionDualIndicatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_fixed_tp_sl: int = 1
    fixed_take_profit_pct: PositiveFloat = 2.0
    fixed_stop_loss_pct: PositiveFloat = 1.0
    min_bars_enabled: bool = True
    min_bars_between_trades: PositiveInt = 5
    trading_direction: str = "Both"
    atr_length_1: PositiveInt = 7
    atr_multiplier_1: PositiveFloat = 4.0
    atr_length_2: PositiveInt = 14
    atr_multiplier_2: PositiveFloat = 3.618
    atr_length_3: PositiveInt = 21
    atr_multiplier_3: PositiveFloat = 3.5
    atr_length_4: PositiveInt = 28
    atr_multiplier_4: PositiveFloat = 3.382
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    warmup_days: PositiveInt = 17
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class SparkDynamicPositionDualIndicator(Strategy):
    """Port the SPARK four-trend and RSI entries without changing their direction.

    Managed runtime (Strategy Refactor V3): the source initial-equity
    ``portfolio_percentage x leverage`` notional becomes ``order_fraction`` of
    ``initial_capital x leverage`` through the shared capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and opens the new side only after ``on_position_closed`` proves the account
    flat with no pending orders. The source close-derived take-profit/stop levels are
    kept; because they re-anchor on repeated signals and are lost on restart, the same
    ``fixed_stop_loss_pct`` is also checked on completed bars from the actual average
    entry (``avg_px_open``) and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SparkDynamicPositionDualIndicatorConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.fixed_stop_loss_pct < 100.0:
            raise ValueError("fixed_stop_loss_pct must be at least 0.1 and below 100")
        if config.use_fixed_tp_sl not in (0, 1):
            raise ValueError("use_fixed_tp_sl must be 0 or 1")
        if config.trading_direction not in ("Long", "Short", "Both"):
            raise ValueError("trading_direction must be Long, Short, or Both")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")

        self.instrument: Instrument | None = None
        lengths = (
            config.atr_length_1,
            config.atr_length_2,
            config.atr_length_3,
            config.atr_length_4,
        )
        self._atrs = tuple(
            AverageTrueRange(length, ma_type=MovingAverageType.WILDER) for length in lengths
        )
        self._multipliers = (
            float(config.atr_multiplier_1),
            float(config.atr_multiplier_2),
            float(config.atr_multiplier_3),
            float(config.atr_multiplier_4),
        )
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._trend_states: list[TrendFlowState | None] = [None, None, None, None]
        self._bars_since: int | None = None
        self._target_price: float | None = None
        self._stop_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._clear_exit_levels()
            if self._latch_exit(in_position):
                self._update_state(bar)
                return
            is_long = is_short = in_position = False
        if in_position and self._active_exit_hit(bar, is_long):
            if not self._has_pending_orders():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_levels()
            self._update_state(bar)
            return

        state = self._update_state(bar)
        if state is None or self._has_pending_orders():
            return
        directions, rsi_value = state
        long_signal, short_signal = entry_signals(
            directions,
            rsi_value,
            float(self.config.rsi_oversold),
            float(self.config.rsi_overbought),
            self.config.trading_direction,
            self.config.min_bars_enabled,
            self._bars_since,
            int(self.config.min_bars_between_trades),
        )
        close = bar.close.as_double()
        if long_signal:
            if not is_long:
                self._open_or_reverse(OrderSide.BUY, close, in_position)
            self._target_price, self._stop_price = exit_levels(
                close,
                True,
                float(self.config.fixed_take_profit_pct),
                float(self.config.fixed_stop_loss_pct),
            )
        elif short_signal:
            if not is_short:
                self._open_or_reverse(OrderSide.SELL, close, in_position)
            self._target_price, self._stop_price = exit_levels(
                close,
                False,
                float(self.config.fixed_take_profit_pct),
                float(self.config.fixed_stop_loss_pct),
            )

    def _open_or_reverse(self, side: OrderSide, price: float, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """fixed_stop_loss_pct from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.fixed_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_state(self, bar: Bar) -> tuple[tuple[int, int, int, int], float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.rsi.update_raw(close)
        for atr in self._atrs:
            atr.update_raw(high, low, close)
        if not self.rsi.initialized or not all(atr.initialized for atr in self._atrs):
            return None

        for index, (atr, multiplier) in enumerate(zip(self._atrs, self._multipliers)):
            self._trend_states[index] = update_trend_flow(
                close,
                high,
                low,
                atr.value,
                multiplier,
                self._trend_states[index],
            )
        directions = tuple(state.direction for state in self._trend_states if state is not None)
        if len(directions) != 4:
            return None
        reference = directions == (1, 1, 1, 1) if self.config.trading_direction == "Long" else directions == (-1, -1, -1, -1)
        self._bars_since = bars_since_reference(self._bars_since, reference)
        return (directions[0], directions[1], directions[2], directions[3]), self.rsi.value

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None or float(quantity) <= 0.0:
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

    def _active_exit_hit(self, bar: Bar, is_long: bool) -> bool:
        if self._target_price is None or self._stop_price is None:
            return False
        return exit_was_hit(
            bar.high.as_double(),
            bar.low.as_double(),
            is_long,
            self._target_price,
            self._stop_price,
        )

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

    def _clear_exit_levels(self) -> None:
        self._target_price = None
        self._stop_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_exit_levels()
