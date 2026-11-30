from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "one-two-three-starc"


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return PineScript stoch(close, high, low, length)."""
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and equal length")
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    """Update the persistent 123 Reversal direction from the source rules."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def starc_state(
    close: float,
    *,
    moving_average: float,
    atr: float,
    multiplier: float,
    previous: int,
) -> int:
    """Update the persistent STARC breakout direction."""
    upper = moving_average + atr * multiplier
    lower = moving_average - atr * multiplier
    if close > upper:
        return 1
    if close < lower:
        return -1
    return previous


def combined_direction(reversal: int, starc: int, *, trade_reverse: bool) -> int:
    """Combine agreeing component states and optionally reverse the result."""
    direction = reversal if reversal == starc else 0
    return -direction if trade_reverse else direction


class OneTwoThreeStarcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 434165 123 Reversal and STARC combo."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "5-MINUTE-LAST-INTERNAL"
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    starc_ma_period: PositiveInt = 5
    atr_period: PositiveInt = 15
    starc_multiplier: PositiveFloat = 1.33
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.767


class OneTwoThreeStarc(Strategy):
    """Faithful migration of the persistent-state combo in FMZ 434165.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1 BTC ``quantity``). A combined-direction flip closes reduce-only first and opens only
    in ``on_position_closed`` once flat with nothing pending. The source exits only on a
    disagreement or flip, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: OneTwoThreeStarcConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            prefix, _, origin = source.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{prefix}-{origin}",
            )
        history = max(config.stochastic_period, config.starc_ma_period, 3)
        self.highs: deque[float] = deque(maxlen=history)
        self.lows: deque[float] = deque(maxlen=history)
        self.closes: deque[float] = deque(maxlen=history)
        self.raw_stochastic: deque[float] = deque(maxlen=config.stochastic_k_smoothing)
        self.fast_values: deque[float] = deque(maxlen=config.stochastic_d_period)
        self._previous_close: float | None = None
        self._atr_value: float | None = None
        self._atr_seed: deque[float] = deque(maxlen=config.atr_period)
        self._reversal = 0
        self._starc = 0
        self._source_bars: list[Bar] = []
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._collect_source_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._collect_source_bar(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction is None or self._has_pending_orders():
            return
        close = bar.close.as_double()
        if direction == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if direction == 1 and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif direction == -1 and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _collect_source_bar(self, bar: Bar) -> int | None:
        """Aggregate nine source bars into each original 45-minute bar."""
        self._source_bars.append(bar)
        if len(self._source_bars) < 9:
            return
        bars = self._source_bars
        self._source_bars = []
        return self._process_values(
            high=max(item.high.as_double() for item in bars),
            low=min(item.low.as_double() for item in bars),
            close=bars[-1].close.as_double(),
        )

    def _process_values(self, *, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        self._update_atr(true_range)
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        if len(self.closes) < self.config.stochastic_period:
            return
        raw = stochastic_value(
            close,
            tuple(self.highs)[-self.config.stochastic_period :],
            tuple(self.lows)[-self.config.stochastic_period :],
        )
        if raw is None:
            return
        self.raw_stochastic.append(raw)
        if len(self.raw_stochastic) < self.config.stochastic_k_smoothing:
            return
        fast = sum(self.raw_stochastic) / len(self.raw_stochastic)
        self.fast_values.append(fast)
        if (
            len(self.fast_values) < self.config.stochastic_d_period
            or len(self.closes) < self.config.starc_ma_period
            or self._atr_value is None
        ):
            return
        slow = sum(self.fast_values) / len(self.fast_values)
        self._reversal = reversal_state(
            tuple(self.closes)[-3:],  # type: ignore[arg-type]
            fast=fast,
            slow=slow,
            level=self.config.stochastic_level,
            previous=self._reversal,
        )
        moving_average = sum(tuple(self.closes)[-self.config.starc_ma_period :]) / self.config.starc_ma_period
        self._starc = starc_state(
            close,
            moving_average=moving_average,
            atr=self._atr_value,
            multiplier=self.config.starc_multiplier,
            previous=self._starc,
        )
        direction = combined_direction(
            self._reversal,
            self._starc,
            trade_reverse=self.config.trade_reverse,
        )
        return direction

    def _update_atr(self, true_range: float) -> None:
        if self._atr_value is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == self.config.atr_period:
                self._atr_value = sum(self._atr_seed) / self.config.atr_period
            return
        period = self.config.atr_period
        self._atr_value = (self._atr_value * (period - 1) + true_range) / period

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.raw_stochastic.clear()
        self.fast_values.clear()
        self._previous_close = None
        self._atr_value = None
        self._atr_seed.clear()
        self._reversal = 0
        self._starc = 0
        self._source_bars.clear()
        self._exit_pending = False
        self._deferred_entry = None
