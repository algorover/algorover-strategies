"""Daily SMA crossover strategy filtered by ADX and Choppiness Index."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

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


STRATEGY_SLUG = "ma-crossover-adx-choppiness-filter"


def crossover_actions(
    *,
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    adx: float,
    choppiness: float,
    adx_threshold: float,
    maximum_choppiness: float,
) -> tuple[str | None, bool, bool]:
    """Return ``(entry, close_long, close_short)`` for one completed bar."""
    crossed_up = previous_fast <= previous_slow and fast > slow
    crossed_down = previous_fast >= previous_slow and fast < slow
    filter_passed = adx > adx_threshold and choppiness <= maximum_choppiness
    entry = "LONG" if crossed_up and filter_passed else "SHORT" if crossed_down and filter_passed else None
    return entry, crossed_down, crossed_up


class _Rma:
    """Pine-compatible running moving average seeded by a simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float | None) -> float | None:
        """Consume one valid observation and return the current average, if ready."""
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class MaCrossoverAdxChoppinessFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_period: PositiveInt = 9
    slow_sma_period: PositiveInt = 21
    adx_period: PositiveInt = 7
    adx_threshold: PositiveFloat = 20.0
    choppiness_period: PositiveInt = 7
    choppiness_offset: int = 0
    maximum_choppiness: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.223221


class MaCrossoverAdxChoppinessFilter(Strategy):
    """Trade completed daily SMA crosses only in an ADX-confirmed trend regime.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the source
    fixed ``trade_size`` of 1 unit). An every-cross exit is kept; a filtered entry against
    an open position closes it reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending. The source has no stop; the
    added ``stop_loss_pct`` closes when a completed bar breaches that distance from the
    actual average entry (so it also covers a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MaCrossoverAdxChoppinessFilterConfig) -> None:
        super().__init__(config)
        if config.fast_sma_period >= config.slow_sma_period:
            raise ValueError("fast_sma_period must be less than slow_sma_period")
        if config.choppiness_offset < 0:
            raise ValueError("choppiness_offset must be non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=config.slow_sma_period)
        self._true_ranges: deque[float] = deque(maxlen=config.choppiness_period)
        self._highs: deque[float] = deque(maxlen=config.choppiness_period)
        self._lows: deque[float] = deque(maxlen=config.choppiness_period)
        self._atr = _Rma(config.adx_period)
        self._plus_dm = _Rma(config.adx_period)
        self._minus_dm = _Rma(config.adx_period)
        self._adx = _Rma(config.adx_period)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        actions = self._signal(bar)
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
        if actions is None or self._has_pending():
            return

        entry, close_long, close_short = actions
        close = bar.close.as_double()
        if entry == "LONG" and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif entry == "SHORT" and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
        elif (close_long and is_long) or (close_short and is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _signal(self, bar: Bar) -> tuple[str | None, bool, bool] | None:
        """Advance indicators and return ``(entry, close_long, close_short)`` when ready."""
        snapshot = self._update(bar)
        if snapshot is None:
            return None
        return crossover_actions(
            previous_fast=snapshot[0],
            previous_slow=snapshot[1],
            fast=snapshot[2],
            slow=snapshot[3],
            adx=snapshot[4],
            choppiness=snapshot[5],
            adx_threshold=float(self.config.adx_threshold),
            maximum_choppiness=float(self.config.maximum_choppiness),
        )

    def _update(self, bar: Bar) -> tuple[float, float, float, float, float, float] | None:
        """Update indicators and return prior/current SMA plus current filters when ready."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_close = self._previous_close if self._previous_close is not None else 0.0
        prior_high = self._previous_high if self._previous_high is not None else 0.0
        prior_low = self._previous_low if self._previous_low is not None else 0.0

        true_range = max(high - low, abs(high - prior_close), abs(low - prior_close))
        up_move = high - prior_high
        down_move = prior_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0

        atr = self._atr.update(true_range)
        smoothed_plus = self._plus_dm.update(plus_dm)
        smoothed_minus = self._minus_dm.update(minus_dm)
        if atr is not None and atr != 0.0 and smoothed_plus is not None and smoothed_minus is not None:
            plus_di = 100.0 * smoothed_plus / atr
            minus_di = 100.0 * smoothed_minus / atr
            denominator = plus_di + minus_di
            self._adx.update(100.0 * abs(plus_di - minus_di) / denominator if denominator != 0.0 else None)

        self._closes.append(close)
        self._true_ranges.append(true_range)
        self._highs.append(high)
        self._lows.append(low)
        fast = self._simple_average(self.config.fast_sma_period)
        slow = self._simple_average(self.config.slow_sma_period)
        choppiness = self._choppiness()

        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._previous_fast = fast
        self._previous_slow = slow
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

        if previous_fast is None or previous_slow is None or fast is None or slow is None or self._adx.value is None or choppiness is None:
            return None
        return previous_fast, previous_slow, fast, slow, self._adx.value, choppiness

    def _simple_average(self, period: int) -> float | None:
        if len(self._closes) < period:
            return None
        values = list(self._closes)[-period:]
        return sum(values) / period

    def _choppiness(self) -> float | None:
        period = self.config.choppiness_period
        if period <= 1 or len(self._true_ranges) < period:
            return None
        price_range = max(self._highs) - min(self._lows)
        if price_range == 0.0:
            return 0.0
        range_sum = sum(self._true_ranges)
        if range_sum <= 0.0:
            return float("-inf")
        return 100.0 * log(range_sum / price_range) / log(float(period))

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._true_ranges.clear()
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._previous_fast = None
        self._previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
