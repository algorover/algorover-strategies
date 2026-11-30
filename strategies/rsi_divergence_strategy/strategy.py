from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _is_pivot(values: list[float], left: int, right: int, find_low: bool) -> bool:
    """Return whether the right-offset candidate is a strict local pivot."""
    required = left + right + 1
    if len(values) < required:
        return False
    window = values[-required:]
    candidate = window[left]
    neighbors = window[:left] + window[left + 1 :]
    if find_low:
        return all(candidate < value for value in neighbors)
    return all(candidate > value for value in neighbors)


STRATEGY_SLUG = "rsi-divergence-strategy"
# Source bound: at most two submitted long entries per position cycle.
MAX_ENTRIES = 2


class RsiDivergenceStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    pivot_right: PositiveInt = 3
    pivot_left: PositiveInt = 1
    take_profit_rsi_level: float = 80.0
    range_upper: PositiveInt = 60
    range_lower: PositiveInt = 5
    enable_regular_bullish: bool = True
    enable_hidden_bullish: bool = True
    enable_regular_bearish: bool = True
    enable_hidden_bearish: bool = False
    stop_loss_type: str = "NONE"
    stop_loss_pct: float = 5.0
    atr_length: PositiveInt = 14
    atr_multiplier: float = 3.5
    ema_rsi_length: PositiveInt = 20
    fast_ema_length: PositiveInt = 14
    hard_stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122292
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.03


class RsiDivergenceStrategy(Strategy):
    """Long-only RSI pivot divergence strategy migrated from FMZ 432315.

    A confirmed regular or hidden bullish divergence opens or adds to a long,
    with at most two submitted entries per position cycle. With the default
    stop mode, an RSI cross above the take-profit level or a regular bearish
    divergence closes the position. Optional percentage and ATR modes reproduce
    the source trailing-stop recurrence. The source ATR multiplier is retained
    as configuration but is not used by its PineScript order logic.

    Each entry (at most ``MAX_ENTRIES`` per cycle, cross-event) is sized through the
    shared managed capital-fraction decision with the Runtime exposure snapshot, so the
    second leg counts the first leg's filled gross exposure (the source's fixed two-unit
    trade size maps to ``order_fraction`` per leg). Nautilus RSI is 0–1 while
    ``take_profit_rsi_level`` keeps the source 0–100 value, so the RSI take-profit cross
    never fires at the default preset (signal logic kept unchanged by owner decision).
    The added ``hard_stop_loss_pct`` loss exit (not in the source) closes reduce-only when
    a signal bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending; a net
    position without a strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed per-leg sizing, hard_stop_loss_pct
    loss exit and exit latch.
    """

    def __init__(self, config: RsiDivergenceStrategyConfig) -> None:
        super().__init__(config)
        if config.range_lower > config.range_upper:
            raise ValueError("range_lower must not exceed range_upper")
        if config.stop_loss_type not in {"NONE", "PERC", "ATR"}:
            raise ValueError("stop_loss_type must be NONE, PERC, or ATR")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.hard_stop_loss_pct < 100:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        if config.order_fraction * MAX_ENTRIES > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x MAX_ENTRIES exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        window_size = int(config.pivot_left + config.pivot_right + 1)
        self._rsi_window: deque[float] = deque(maxlen=window_size)
        self._low_window: deque[float] = deque(maxlen=window_size)
        self._high_window: deque[float] = deque(maxlen=window_size)
        self._rsi_bar_index = -1
        self._previous_low_pivot: tuple[int, float, float] | None = None
        self._previous_high_pivot: tuple[int, float, float] | None = None
        self._previous_rsi: float | None = None
        self._previous_close: float | None = None
        self._close_before_current: float | None = None
        self._atr_value: float | None = None
        self._atr_seed: list[float] = []
        self._trailing_stop: float | None = None
        self._entry_count = 0
        self._exit_pending = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        was_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = was_long or is_short
        has_pending = self._has_pending()
        if not in_position and not has_pending:
            self._entry_count = 0
            self._trailing_stop = None

        signals = self._advance(bar)
        stop_hit = in_position and self._hard_stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=was_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            was_long = False
            has_pending = False
        if signals is None:
            return
        regular_bull, hidden_bull, regular_bear, _hidden_bear = signals

        bullish_entry = (
            (self.config.enable_regular_bullish and regular_bull)
            or (self.config.enable_hidden_bullish and hidden_bull)
        )
        if bullish_entry and self._entry_count < MAX_ENTRIES and not has_pending:
            if self._submit_entry(bar.close.as_double()):
                self._entry_count += 1

        close = bar.close.as_double()
        rsi_now = float(self._rsi.value)
        crossed_take_profit = (
            self._previous_rsi is not None
            and self._previous_rsi <= self.config.take_profit_rsi_level
            and rsi_now > self.config.take_profit_rsi_level
        )
        bearish_exit = self.config.enable_regular_bearish and regular_bear

        should_close = False
        if was_long and self.config.stop_loss_type == "NONE":
            should_close = crossed_take_profit or bearish_exit
        elif was_long:
            should_close = self._trailing_stop_crossed(close)

        if should_close:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0
            self._trailing_stop = None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._entry_count = 0
        self._trailing_stop = None
        return False

    def _hard_stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.hard_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._update_atr(high, low, close)

        previous_rsi = float(self._rsi.value) if self._rsi.initialized else None
        self._rsi.update_raw(close)
        self._previous_rsi = previous_rsi
        if not self._rsi.initialized:
            return None

        self._rsi_bar_index += 1
        self._rsi_window.append(float(self._rsi.value))
        self._low_window.append(low)
        self._high_window.append(high)
        return self._detect_divergences()

    def _detect_divergences(self) -> tuple[bool, bool, bool, bool]:
        rsi_values = list(self._rsi_window)
        left = int(self.config.pivot_left)
        right = int(self.config.pivot_right)
        required = left + right + 1
        if len(rsi_values) < required:
            return False, False, False, False

        candidate_index = self._rsi_bar_index - right
        candidate_rsi = rsi_values[left]
        candidate_low = list(self._low_window)[left]
        candidate_high = list(self._high_window)[left]
        regular_bull = hidden_bull = regular_bear = hidden_bear = False

        if _is_pivot(rsi_values, left, right, find_low=True):
            prior = self._previous_low_pivot
            if prior is not None and self._pivot_in_range(candidate_index, prior[0]):
                regular_bull = candidate_low < prior[2] and candidate_rsi > prior[1]
                hidden_bull = candidate_low > prior[2] and candidate_rsi < prior[1]
            self._previous_low_pivot = (candidate_index, candidate_rsi, candidate_low)

        if _is_pivot(rsi_values, left, right, find_low=False):
            prior = self._previous_high_pivot
            if prior is not None and self._pivot_in_range(candidate_index, prior[0]):
                regular_bear = candidate_high > prior[2] and candidate_rsi < prior[1]
                hidden_bear = candidate_high < prior[2] and candidate_rsi > prior[1]
            self._previous_high_pivot = (candidate_index, candidate_rsi, candidate_high)

        return regular_bull, hidden_bull, regular_bear, hidden_bear

    def _pivot_in_range(self, current_index: int, previous_index: int) -> bool:
        bars_since_shifted_pivot = current_index - previous_index - 1
        return self.config.range_lower <= bars_since_shifted_pivot <= self.config.range_upper

    def _update_atr(self, high: float, low: float, close: float) -> None:
        self._close_before_current = self._previous_close
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        length = int(self.config.atr_length)
        if self._atr_value is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == length:
                self._atr_value = sum(self._atr_seed) / length
            return
        self._atr_value = ((self._atr_value * (length - 1)) + true_range) / length

    def _trailing_stop_crossed(self, close: float) -> bool:
        if self.config.stop_loss_type == "ATR":
            if self._atr_value is None:
                return False
            distance = self.config.stop_loss_pct * self._atr_value
        else:
            distance = close * self.config.stop_loss_pct / 100.0

        current_low = list(self._low_window)[-1]
        candidate = current_low - distance
        prior_stop = self._trailing_stop
        self._trailing_stop = candidate if prior_stop is None else max(candidate, prior_stop)
        if prior_stop is None or self._close_before_current is None:
            return False
        return self._close_before_current >= prior_stop and close < self._trailing_stop

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._rsi_window.clear()
        self._low_window.clear()
        self._high_window.clear()
        self._rsi_bar_index = -1
        self._previous_low_pivot = None
        self._previous_high_pivot = None
        self._previous_rsi = None
        self._previous_close = None
        self._close_before_current = None
        self._atr_value = None
        self._atr_seed.clear()
        self._trailing_stop = None
        self._entry_count = 0
        self._exit_pending = False
