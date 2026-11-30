from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import HullMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-moving-average-tracking-strategy"

PriceSource = Literal["open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"]
MovingAverageName = Literal["SMA", "EMA", "WMA", "HMA"]


def select_price_source(
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    source: PriceSource,
) -> float:
    """Return the Pine-compatible price source for one completed bar."""
    if source == "open":
        return open_
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "close":
        return close
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + close + close) / 4.0
    if source == "ohlc4":
        return (open_ + high + low + close) / 4.0
    raise ValueError(f"Unsupported price_source: {source}")


def heikin_ashi_values(
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    previous_open: float | None,
    previous_close: float | None,
) -> tuple[float, float, float, float]:
    """Return (open, high, low, close) for the next Heikin-Ashi bar."""
    ha_close = (open_ + high + low + close) / 4.0
    if previous_open is None or previous_close is None:
        ha_open = (open_ + close) / 2.0
    else:
        ha_open = (previous_open + previous_close) / 2.0
    return ha_open, max(high, ha_open, ha_close), min(low, ha_open, ha_close), ha_close


def update_trailing_stop(
    *,
    source: float,
    previous_source: float | None,
    previous_stop: float | None,
    loss_distance: float,
) -> float:
    """Apply one recursive UT Bot ATR trailing-stop update."""
    prior_stop = previous_stop or 0.0
    if previous_source is not None and source > prior_stop and previous_source > prior_stop:
        return max(prior_stop, source - loss_distance)
    if previous_source is not None and source < prior_stop and previous_source < prior_stop:
        return min(prior_stop, source + loss_distance)
    if source > prior_stop:
        return source - loss_distance
    return source + loss_distance


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


def crossover(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    """Return true when series A crosses strictly above series B."""
    return previous_a <= previous_b and current_a > current_b


def signal_direction(
    *,
    previous_ma: float,
    previous_stop: float,
    moving_average: float,
    trailing_stop: float,
    source: float,
) -> str | None:
    """Return LONG or SHORT for the source strategy crossover, else None."""
    if source > trailing_stop and crossover(
        previous_ma,
        previous_stop,
        moving_average,
        trailing_stop,
    ):
        return "LONG"
    if source < trailing_stop and crossover(
        previous_stop,
        previous_ma,
        trailing_stop,
        moving_average,
    ):
        return "SHORT"
    return None


def profit_exit_reason(
    *,
    open_profit: float,
    take_profit: float,
    stop_loss: float,
) -> str | None:
    """Return TP or SL using Pine's strict open-profit thresholds."""
    if open_profit > take_profit:
        return "TP"
    if open_profit < -stop_loss:
        return "SL"
    return None


class _WeightedMovingAverage:
    """Small WMA adapter matching the indicator interface used by the strategy."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    def update_raw(self, value: float) -> None:
        self._values.append(value)
        denominator = len(self._values) * (len(self._values) + 1) / 2.0
        self.value = sum(weight * item for weight, item in enumerate(self._values, 1)) / denominator

    def reset(self) -> None:
        self._values.clear()
        self.value = 0.0


class DynamicMovingAverageTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Dynamic Moving Average Tracking strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    allow_buy: bool = True
    allow_sell: bool = False
    use_heikin_ashi: bool = False
    price_source: PriceSource = "open"
    moving_average_type: MovingAverageName = "HMA"
    ma_period: PositiveInt = 2
    sensitivity: PositiveFloat = 1.0
    atr_period: PositiveInt = 11
    take_profit: PositiveFloat = 50000.0
    stop_loss: PositiveFloat = 50000.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 11
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicMovingAverageTracking(Strategy):
    """Bar-based port of FMZ strategy 433137.

    The strategy updates a Wilder ATR trailing stop and the selected moving
    average from the configured bar price source. A moving-average crossover
    opens or reverses positions in enabled directions. Opposite disabled
    signals close the current position. Profit exits use account-currency
    open PnL, matching the source strategy's fixed dollar thresholds.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. A reversal closes the open side reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) is checked on
    completed bars from the actual average fill and latches a reduce-only exit until flat.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the account-balance
    ``notional_fraction``; close-then-open reversal; stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicMovingAverageTrackingConfig) -> None:
        super().__init__(config)
        if not config.allow_buy and not config.allow_sell:
            raise ValueError("At least one direction must be enabled")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self.moving_average = self._build_moving_average(config.moving_average_type, config.ma_period)
        self._previous_source: float | None = None
        self._previous_ma: float | None = None
        self._trailing_stop: float | None = None
        self._ha_open: float | None = None
        self._ha_close: float | None = None

    @staticmethod
    def _build_moving_average(name: MovingAverageName, period: int):
        if name == "SMA":
            return SimpleMovingAverage(period)
        if name == "EMA":
            return ExponentialMovingAverage(period)
        if name == "WMA":
            return _WeightedMovingAverage(period)
        if name == "HMA":
            return HullMovingAverage(period)
        raise ValueError(f"Unsupported moving_average_type: {name}")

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        state = self._update_state(bar)
        if self._guard(bar) or state is None or self._has_pending_orders():
            return

        close = bar.close.as_double()
        open_position = self._open_position()
        if open_position is not None:
            open_profit = self._open_profit(open_position, close)
            if profit_exit_reason(
                open_profit=open_profit,
                take_profit=float(self.config.take_profit),
                stop_loss=float(self.config.stop_loss),
            ) is not None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        direction = signal_direction(**state)
        if direction == "LONG":
            self._handle_signal(OrderSide.BUY, close, open_position)
        elif direction == "SHORT":
            self._handle_signal(OrderSide.SELL, close, open_position)

    def _guard(self, bar: Bar) -> bool:
        """Run the stop/latch path. Returns True while an exit blocks this bar."""
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_state(self, bar: Bar) -> dict[str, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)

        if self.config.use_heikin_ashi:
            open_, high, low, close = heikin_ashi_values(
                open_=open_,
                high=high,
                low=low,
                close=close,
                previous_open=self._ha_open,
                previous_close=self._ha_close,
            )
            self._ha_open = open_
            self._ha_close = close

        source = select_price_source(
            open_=open_,
            high=high,
            low=low,
            close=close,
            source=self.config.price_source,
        )
        self.moving_average.update_raw(source)
        if not self.atr.initialized or not self.moving_average.initialized:
            self._previous_source = source
            return None

        moving_average = float(self.moving_average.value)
        previous_stop = self._trailing_stop
        trailing_stop = update_trailing_stop(
            source=source,
            previous_source=self._previous_source,
            previous_stop=previous_stop,
            loss_distance=float(self.config.sensitivity) * float(self.atr.value),
        )
        previous_ma = self._previous_ma
        self._previous_source = source
        self._previous_ma = moving_average
        self._trailing_stop = trailing_stop
        if previous_ma is None or previous_stop is None:
            return None
        return {
            "previous_ma": previous_ma,
            "previous_stop": previous_stop,
            "moving_average": moving_average,
            "trailing_stop": trailing_stop,
            "source": source,
        }

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _open_profit(self, position, close: float) -> float:
        assert self.instrument is not None
        entry = float(position.avg_px_open)
        quantity = position.quantity.as_double()
        multiplier = float(self.instrument.multiplier)
        direction = 1.0 if self.portfolio.is_net_long(self.config.instrument_id) else -1.0
        return (close - entry) * quantity * multiplier * direction

    def _handle_signal(self, side: OrderSide, price: float, open_position) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        enabled = self.config.allow_buy if side == OrderSide.BUY else self.config.allow_sell
        same_direction = (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        if same_direction:
            return
        if not enabled:
            if open_position is not None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.atr.reset()
        self.moving_average.reset()
        self._previous_source = None
        self._previous_ma = None
        self._trailing_stop = None
        self._ha_open = None
        self._ha_close = None
