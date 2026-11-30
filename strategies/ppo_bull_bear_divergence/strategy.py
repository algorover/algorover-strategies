from __future__ import annotations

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


@dataclass(frozen=True)
class DivergenceSignal:
    """Signals produced after one completed source bar."""

    bullish: bool
    bearish: bool
    oscillator_minimum: bool
    oscillator_maximum: bool


def _finite_min(values: list[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    return min(available) if available else None


def _finite_max(values: list[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    return max(available) if available else None


def _second_latest(values: list[float | None]) -> float | None:
    return values[-2] if len(values) >= 2 else None


def _lt(left: float | None, right: float | None) -> bool:
    return left is not None and right is not None and left < right


def _gt(left: float | None, right: float | None) -> bool:
    return left is not None and right is not None and left > right


class PpoDivergenceDetector:
    """Reproduce the Pine v2 pivot and valuewhen series on completed bars."""

    def __init__(
        self,
        div_lookback_period: int,
        fast_length: int,
        slow_length: int,
        signal_length: int,
        smoother: int,
        long_term_div: bool,
    ) -> None:
        if min(div_lookback_period, fast_length, slow_length, signal_length, smoother) < 1:
            raise ValueError("All periods must be positive")
        self.div_lookback_period = div_lookback_period
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.signal_length = signal_length
        self.smoother = smoother
        self.long_term_div = long_term_div
        self.reset()

    def reset(self) -> None:
        self.opens: list[float] = []
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.oscillator: list[float | None] = []
        self._ppo_values: list[float] = []
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._bars_since_price_min: int | None = None
        self._bars_since_price_max: int | None = None
        self._bars_since_osc_min: int | None = None
        self._bars_since_osc_max: int | None = None
        self._current_price_min: float | None = None
        self._current_price_max: float | None = None
        self._price_min_series: list[float | None] = []
        self._price_max_series: list[float | None] = []
        self._osc_min_values: list[float] = []
        self._osc_max_values: list[float] = []
        self._osc_min_price_values: list[float | None] = []
        self._osc_max_price_values: list[float | None] = []
        self._osc_min_filter_values: list[float | None] = []
        self._osc_max_filter_values: list[float | None] = []
        self._price_min_long_filters: list[float | None] = []
        self._price_max_long_filters: list[float | None] = []

    @staticmethod
    def _next_bars_since(previous: int | None, event: bool) -> int | None:
        if event:
            return 0
        return None if previous is None else previous + 1

    @staticmethod
    def _ema(previous: float | None, value: float, period: int) -> float:
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    def update(self, open_price: float, high: float, low: float) -> DivergenceSignal:
        """Consume one bar and return its entry and exit signal tuple."""
        self.opens.append(open_price)
        self.highs.append(high)
        self.lows.append(low)

        self._fast_ema = self._ema(self._fast_ema, open_price, self.fast_length)
        self._slow_ema = self._ema(self._slow_ema, open_price, self.slow_length)
        ppo = ((self._fast_ema - self._slow_ema) / self._slow_ema) * 100.0
        self._ppo_values.append(ppo)
        smoothed = (
            sum(self._ppo_values[-self.smoother :]) / self.smoother
            if len(self._ppo_values) >= self.smoother
            else None
        )
        self.oscillator.append(smoothed)

        price_min = self._is_price_minimum()
        price_max = self._is_price_maximum()
        osc_min = self._is_oscillator_minimum()
        osc_max = self._is_oscillator_maximum()

        self._bars_since_price_min = self._next_bars_since(
            self._bars_since_price_min, price_min
        )
        self._bars_since_price_max = self._next_bars_since(
            self._bars_since_price_max, price_max
        )
        self._bars_since_osc_min = self._next_bars_since(self._bars_since_osc_min, osc_min)
        self._bars_since_osc_max = self._next_bars_since(self._bars_since_osc_max, osc_max)

        if price_min:
            self._current_price_min = self.lows[-2]
        if price_max:
            self._current_price_max = self.highs[-2]
        self._price_min_series.append(self._current_price_min)
        self._price_max_series.append(self._current_price_max)

        delayed_low = (
            self.lows[-2]
            if price_min
            and self._bars_since_osc_min is not None
            and self._bars_since_osc_min < 3
            else None
        )
        delayed_high = (
            self.highs[-2]
            if price_max
            and self._bars_since_osc_max is not None
            and self._bars_since_osc_max < 3
            else None
        )
        recent_price_min = (
            _finite_min(self._price_min_series[-4:])
            if self._bars_since_price_min is not None and self._bars_since_price_min < 5
            else None
        )
        recent_price_max = (
            _finite_max(self._price_max_series[-4:])
            if self._bars_since_price_max is not None and self._bars_since_price_max < 5
            else None
        )

        if price_min:
            self._price_min_long_filters.append(
                min(self.lows[-self.div_lookback_period :])
                if len(self.lows) >= self.div_lookback_period
                else None
            )
        if price_max:
            self._price_max_long_filters.append(
                max(self.highs[-self.div_lookback_period :])
                if len(self.highs) >= self.div_lookback_period
                else None
            )
        if osc_min:
            assert self.oscillator[-2] is not None
            self._osc_min_values.append(self.oscillator[-2])
            self._osc_min_price_values.append(self._current_price_min)
            self._osc_min_filter_values.append(recent_price_min)
        if osc_max:
            assert self.oscillator[-2] is not None
            self._osc_max_values.append(self.oscillator[-2])
            self._osc_max_price_values.append(self._current_price_max)
            self._osc_max_filter_values.append(recent_price_max)

        y2 = _second_latest(self._osc_max_filter_values)
        y6 = _second_latest(self._osc_min_filter_values)
        y3 = self._osc_max_values[-1] if self._osc_max_values else None
        y4 = _second_latest(self._osc_max_values)
        y7 = self._osc_min_values[-1] if self._osc_min_values else None
        y8 = _second_latest(self._osc_min_values)
        y9 = self._osc_min_price_values[-1] if self._osc_min_price_values else None
        y10 = self._osc_max_price_values[-1] if self._osc_max_price_values else None
        long_bull_filter = _second_latest(self._price_min_long_filters)
        long_bear_filter = _second_latest(self._price_max_long_filters)
        current_osc_min = self._osc_min_values[-1] if self._osc_min_values else None
        current_osc_max = self._osc_max_values[-1] if self._osc_max_values else None
        lookback_osc = [value for value in self.oscillator[-self.div_lookback_period :] if value is not None]
        osc_low = min(lookback_osc) if len(lookback_osc) == self.div_lookback_period else None
        osc_high = max(lookback_osc) if len(lookback_osc) == self.div_lookback_period else None

        bearish = (
            (_gt(y10, y2) and osc_max and _lt(y3, y4))
            or (_gt(delayed_high, y2) and _lt(y3, y4))
            or (
                self.long_term_div
                and osc_max
                and _lt(current_osc_max, osc_high)
                and _gt(y10, long_bear_filter)
            )
            or (
                self.long_term_div
                and _lt(current_osc_max, osc_high)
                and _gt(delayed_high, long_bear_filter)
            )
        )
        bullish = (
            (_lt(y9, y6) and osc_min and _gt(y7, y8))
            or (_lt(delayed_low, y6) and _gt(y7, y8))
            or (
                self.long_term_div
                and osc_min
                and _gt(current_osc_min, osc_low)
                and _lt(y9, long_bull_filter)
            )
            or (
                self.long_term_div
                and _gt(current_osc_min, osc_low)
                and _lt(delayed_low, long_bull_filter)
            )
        )
        return DivergenceSignal(bullish, bearish, osc_min, osc_max)

    def _is_price_minimum(self) -> bool:
        if len(self.lows) < 3:
            return False
        low = self.lows
        standard = low[-1] > low[-2] < low[-3]
        plateau2 = len(low) >= 4 and low[-2] == low[-3] and low[-2] < low[-1] and low[-2] < low[-4]
        plateau3 = len(low) >= 5 and low[-2] == low[-3] == low[-4] and low[-2] < low[-1] and low[-2] < low[-5]
        plateau4 = len(low) >= 6 and low[-2] == low[-3] == low[-4] == low[-5] and low[-2] != 0.0 and low[-2] < low[-1] and low[-2] < low[-6]
        return standard or plateau2 or plateau3 or plateau4

    def _is_price_maximum(self) -> bool:
        if len(self.highs) < 3:
            return False
        high = self.highs
        standard = high[-1] < high[-2] > high[-3]
        plateau2 = len(high) >= 4 and high[-2] == high[-3] and high[-2] > high[-1] and high[-2] > high[-4]
        plateau3 = len(high) >= 5 and high[-2] == high[-3] == high[-4] and high[-2] > high[-1] and high[-2] > high[-5]
        plateau4 = len(high) >= 6 and high[-2] == high[-3] == high[-4] == high[-5] and high[-2] != 0.0 and high[-2] > high[-1] and high[-2] > high[-6]
        return standard or plateau2 or plateau3 or plateau4

    def _is_oscillator_minimum(self) -> bool:
        if len(self.oscillator) < 3 or any(value is None for value in self.oscillator[-3:]):
            return False
        current, pivot, previous = self.oscillator[-1], self.oscillator[-2], self.oscillator[-3]
        return bool(current > pivot < previous)

    def _is_oscillator_maximum(self) -> bool:
        if len(self.oscillator) < 3 or any(value is None for value in self.oscillator[-3:]):
            return False
        current, pivot, previous = self.oscillator[-1], self.oscillator[-2], self.oscillator[-3]
        return bool(current < pivot > previous)


STRATEGY_SLUG = "ppo-bull-bear-divergence"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class PpoBullBearDivergenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the PPO bull and bear divergence strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_term_div: bool = True
    div_lookback_period: PositiveInt = 55
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    smoother: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6394
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class PpoBullBearDivergence(Strategy):
    """Trade PPO divergences and close at opposite oscillator pivots.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The legacy fixed 1 BTC order maps to ``order_fraction``
    0.6394 at leverage 1 (1 x median daily BTCUSDT close 63,939.3 over the benchmark
    window / 100,000). An opposite divergence only closes the open position reduce-only
    (as in the source); a new entry needs a later signal while flat. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending. Shutdown now
    also closes the position reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch and reduce-only shutdown close.
    """

    def __init__(self, config: PpoBullBearDivergenceConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.detector = PpoDivergenceDetector(
            config.div_lookback_period,
            config.fast_length,
            config.slow_length,
            config.signal_length,
            config.smoother,
            config.long_term_div,
        )
        self._exit_pending = False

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
            self._update_detector(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_detector(bar)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if signal.bullish and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.BUY, close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal.bearish and not is_short and not self._has_pending():
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.SELL, close)

        if signal.oscillator_maximum and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if signal.oscillator_minimum and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _update_detector(self, bar: Bar) -> DivergenceSignal:
        return self.detector.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.detector.reset()
