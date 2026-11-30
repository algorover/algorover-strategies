from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


Signal = Literal["LONG", "SHORT"]

STRATEGY_SLUG = "macd-kdj-martingale-pyramiding"
# Float tolerance for the static leg-budget invariant (e.g. 6 x 0.05 vs 0.3).
_ENVELOPE_TOLERANCE = 1e-9


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def combined_signal(
    previous_macd: float,
    previous_macd_signal: float,
    macd: float,
    macd_signal: float,
    previous_k: float,
    previous_d: float,
    k: float,
    d: float,
    enable_long: bool,
    enable_short: bool,
) -> Signal | None:
    """Return a direction only when MACD and KDJ cross together on one bar."""
    if enable_long and crossover(previous_macd, previous_macd_signal, macd, macd_signal) and crossover(
        previous_k,
        previous_d,
        k,
        d,
    ):
        return "LONG"
    if enable_short and crossover(previous_macd_signal, previous_macd, macd_signal, macd) and crossover(
        previous_d,
        previous_k,
        d,
        k,
    ):
        return "SHORT"
    return None


def next_addition_state(
    side: int,
    close: float,
    next_add_price: float,
    rebound_fraction: float,
    pending: bool,
    extreme: float | None,
) -> tuple[bool, float | None, bool]:
    """Return pending, adverse extreme, and add-now for the source rebound flow."""
    if side > 0:
        if close < next_add_price and not pending:
            pending, extreme = True, close
        if pending and extreme is not None:
            if close > extreme * (1.0 + rebound_fraction):
                return False, extreme, True
            extreme = min(extreme, close)
    else:
        if close > next_add_price and not pending:
            pending, extreme = True, close
        if pending and extreme is not None:
            if close < extreme * (1.0 - rebound_fraction):
                return False, extreme, True
            extreme = max(extreme, close)
    return pending, extreme, False


def protective_exit_state(
    side: int,
    prices: tuple[float, float, float, float],
    average_price: float,
    stop_loss_fraction: float,
    take_profit_trigger_fraction: float,
    trailing_stop_fraction: float,
    trailing_active: bool,
    trailing_extreme: float | None,
) -> tuple[bool, bool, float | None]:
    """Evaluate fixed and trailing exits along the bar emulator's OHLC path.

    The return structure is ``(exit_now, trailing_active, trailing_extreme)``.
    """
    stop = average_price * (1.0 - stop_loss_fraction if side > 0 else 1.0 + stop_loss_fraction)
    activation = average_price * (
        1.0 + take_profit_trigger_fraction if side > 0 else 1.0 - take_profit_trigger_fraction
    )
    offset = average_price * trailing_stop_fraction

    for price in prices:
        if (side > 0 and price <= stop) or (side < 0 and price >= stop):
            return True, trailing_active, trailing_extreme

        if not trailing_active and (
            (side > 0 and price >= activation) or (side < 0 and price <= activation)
        ):
            trailing_active = True
            trailing_extreme = price

        if trailing_active:
            assert trailing_extreme is not None
            if side > 0:
                trailing_extreme = max(trailing_extreme, price)
                if price <= trailing_extreme - offset:
                    return True, trailing_active, trailing_extreme
            else:
                trailing_extreme = min(trailing_extreme, price)
                if price >= trailing_extreme + offset:
                    return True, trailing_active, trailing_extreme

    return False, trailing_active, trailing_extreme


def bar_price_path(open_price: float, high: float, low: float, close: float) -> tuple[float, ...]:
    """Return the deterministic TradingView broker-emulator path for one bar."""
    if abs(open_price - high) < abs(open_price - low):
        return open_price, high, low, close
    return open_price, low, high, close


class _Sma:
    """Maintain a fixed-period simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update(self, value: float) -> None:
        self.values.append(value)
        self.value = sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0


class _MacdKdj:
    """Compute Pine-compatible MACD and smoothed stochastic K/D values."""

    def __init__(
        self,
        macd_fast: int,
        macd_slow: int,
        macd_signal: int,
        kdj_length: int,
        smooth_k: int,
        smooth_d: int,
    ) -> None:
        self.fast = ExponentialMovingAverage(macd_fast)
        self.slow = ExponentialMovingAverage(macd_slow)
        self.signal_ema = ExponentialMovingAverage(macd_signal)
        self.highs: deque[float] = deque(maxlen=kdj_length)
        self.lows: deque[float] = deque(maxlen=kdj_length)
        self.smooth_k = _Sma(smooth_k)
        self.smooth_d = _Sma(smooth_d)
        self.macd = 0.0
        self.macd_signal = 0.0
        self.k = 0.0
        self.d = 0.0
        self.previous: tuple[float, float, float, float] | None = None

    @property
    def initialized(self) -> bool:
        return self.previous is not None and self.signal_ema.initialized and self.smooth_d.initialized

    def update(self, high: float, low: float, close: float) -> None:
        previous_values = (self.macd, self.macd_signal, self.k, self.d)
        was_ready = self.signal_ema.initialized and self.smooth_d.initialized

        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if self.fast.initialized and self.slow.initialized:
            self.macd = self.fast.value - self.slow.value
            self.signal_ema.update_raw(self.macd)
            if self.signal_ema.initialized:
                self.macd_signal = self.signal_ema.value

        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) == self.highs.maxlen:
            price_range = max(self.highs) - min(self.lows)
            stochastic = 0.0 if price_range == 0.0 else 100.0 * (close - min(self.lows)) / price_range
            self.smooth_k.update(stochastic)
            if self.smooth_k.initialized:
                self.k = self.smooth_k.value
                self.smooth_d.update(self.k)
                if self.smooth_d.initialized:
                    self.d = self.smooth_d.value

        now_ready = self.signal_ema.initialized and self.smooth_d.initialized
        if was_ready and now_ready:
            self.previous = previous_values

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal_ema.reset()
        self.highs.clear()
        self.lows.clear()
        self.smooth_k.reset()
        self.smooth_d.reset()
        self.macd = self.macd_signal = self.k = self.d = 0.0
        self.previous = None


class MacdKdjMartingalePyramidingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ strategy 474057."""

    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 9
    macd_slow_length: PositiveInt = 26
    macd_signal_smoothing: PositiveInt = 9
    kdj_length: PositiveInt = 14
    kdj_smooth_k: PositiveInt = 3
    kdj_smooth_d: PositiveInt = 3
    enable_long: bool = True
    enable_short: bool = True
    max_additions: PositiveInt = 5
    add_position_percent: PositiveFloat = 1.0
    rebound_percent: PositiveFloat = 0.5
    add_multiplier: PositiveFloat = 1.0
    take_profit_trigger: PositiveFloat = 2.0
    trailing_stop_percent: PositiveFloat = 0.3
    stop_loss_percent: PositiveFloat = 6.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    # Base leg fraction: legacy initial_order_notional 50000 / (100000 x 10).
    order_fraction: PositiveFloat = 0.05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


def leg_budget_multiple(max_additions: int, add_multiplier: float) -> float:
    """Return the sum of leg multipliers: the initial leg plus every bounded addition."""
    return sum(float(add_multiplier) ** index for index in range(int(max_additions) + 1))


class MacdKdjMartingalePyramiding(Strategy):
    """Run the one-hour MACD-KDJ pyramiding lifecycle from FMZ strategy 474057.

    V3 topology: cross-event pyramid in one netting position, an initial leg plus at
    most ``max_additions`` (source bound <= 10) rebound additions, one per bar and
    never while an order is pending. Every leg is one exposure-increasing market order
    sized by the shared managed capital-fraction decision: the base leg is
    ``initial_capital x leverage x order_fraction`` (legacy 50000 notional =
    100000 x 10 x 0.05) and addition ``n`` uses the source's
    ``add_multiplier ** n`` as a bounded ``strategy_size_multiplier``, against the
    Runtime snapshot of current equity, filled legs and reserved opening orders. The
    static invariant ``order_fraction x sum(add_multiplier ** i, i = 0..max_additions)
    <= max_total_exposure_fraction <= 1`` bounds the whole martingale sequence.
    The source's fixed stop from the actual average fill and its trailing take-profit
    are kept; any protective exit now cancels open orders and latches reduce-only
    closes until actually flat with no pending orders. Both exits derive from
    ``avg_px_open``, so a position found after a restart stays protected; its leg
    count is unknown, so it receives no additions, and a net position without a
    strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed per-leg sizing with bounded
    martingale multiplier, exit latch and restart leg guard.
    """

    def __init__(self, config: MacdKdjMartingalePyramidingConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("The MACD fast length must be less than the slow length")
        if config.max_additions > 10:
            raise ValueError("The maximum additions value cannot exceed 10")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if (
            config.order_fraction
            * leg_budget_multiple(config.max_additions, config.add_multiplier)
            > config.max_total_exposure_fraction + _ENVELOPE_TOLERANCE
        ):
            raise ValueError(
                "order_fraction x martingale leg multiples exceeds exposure envelope",
            )
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        if not 0.01 <= config.trailing_stop_percent < 100.0:
            raise ValueError("trailing_stop_percent must be at least 0.01 and below 100")

        self.instrument: Instrument | None = None
        self.indicator = _MacdKdj(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_smoothing),
            int(config.kdj_length),
            int(config.kdj_smooth_k),
            int(config.kdj_smooth_d),
        )
        self.position_side = 0
        self.additions = 0
        self.next_add_price = 0.0
        self.add_pending = False
        self.adverse_extreme: float | None = None
        self.trailing_active = False
        self.trailing_extreme: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        position = self._open_position()
        instrument_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(
            instrument_id,
        )
        if self._exit_pending or (in_position and position is None):
            # Net position without a strategy position record: exit rather than hold it.
            if self._latch_exit(in_position):
                self._update_indicator(bar)
                return
            position = None
        if position is not None and not self._has_pending_orders():
            side = 1 if position.is_long else -1
            exit_now, self.trailing_active, self.trailing_extreme = protective_exit_state(
                side,
                bar_price_path(
                    bar.open.as_double(),
                    bar.high.as_double(),
                    bar.low.as_double(),
                    bar.close.as_double(),
                ),
                position.avg_px_open,
                float(self.config.stop_loss_percent) / 100.0,
                float(self.config.take_profit_trigger) / 100.0,
                float(self.config.trailing_stop_percent) / 100.0,
                self.trailing_active,
                self.trailing_extreme,
            )
            if exit_now:
                self._latch_exit(True)
                self._update_indicator(bar)
                return

            self._evaluate_addition(side, bar.close.as_double())

        self._update_indicator(bar)
        position = self._open_position()
        if position is None and not self._has_pending_orders():
            self._reset_position_state()
            signal = self._signal()
            if signal is not None:
                self._open_initial(signal, bar.close.as_double())

    def _update_indicator(self, bar: Bar) -> None:
        self.indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _signal(self) -> Signal | None:
        if not self.indicator.initialized or self.indicator.previous is None:
            return None
        previous_macd, previous_signal, previous_k, previous_d = self.indicator.previous
        return combined_signal(
            previous_macd,
            previous_signal,
            self.indicator.macd,
            self.indicator.macd_signal,
            previous_k,
            previous_d,
            self.indicator.k,
            self.indicator.d,
            self.config.enable_long,
            self.config.enable_short,
        )

    def _open_position(self):
        """Return the current strategy position, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_position_closed(self, event) -> None:
        if self._exit_pending and self._open_position() is None and not self._has_pending_orders():
            self._exit_pending = False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _open_initial(self, signal: Signal, close: float) -> None:
        side = 1 if signal == "LONG" else -1
        quantity = self._qty(close)
        if quantity is not None and self._submit_market(side, quantity):
            self.position_side = side
            self.next_add_price = close * (
                1.0 - float(self.config.add_position_percent) / 100.0
                if side > 0
                else 1.0 + float(self.config.add_position_percent) / 100.0
            )

    def _evaluate_addition(self, side: int, close: float) -> None:
        if self.additions >= int(self.config.max_additions):
            return
        if self.position_side != side:
            # Leg state unknown (e.g. after a restart): the protective exits still apply
            # from avg_px_open, but no addition may exceed the bounded sequence.
            return
        self.add_pending, self.adverse_extreme, add_now = next_addition_state(
            side,
            close,
            self.next_add_price,
            float(self.config.rebound_percent) / 100.0,
            self.add_pending,
            self.adverse_extreme,
        )
        if not add_now:
            return

        multiplier = float(self.config.add_multiplier) ** (self.additions + 1)
        quantity = self._qty(close, strategy_size_multiplier=multiplier)
        if quantity is not None and self._submit_market(side, quantity):
            self.additions += 1
            reference = min(self.next_add_price, close) if side > 0 else max(self.next_add_price, close)
            fraction = float(self.config.add_position_percent) / 100.0
            self.next_add_price = reference * (1.0 - fraction if side > 0 else 1.0 + fraction)
            self.add_pending = False

    def _submit_market(self, side: int, quantity) -> bool:
        """Submit a sized market order and return whether submission was possible."""
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side > 0 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                "strategy_size_multiplier": strategy_size_multiplier,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _reset_position_state(self) -> None:
        self.position_side = 0
        self.additions = 0
        self.next_add_price = 0.0
        self.add_pending = False
        self.adverse_extreme = None
        self.trailing_active = False
        self.trailing_extreme = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self._reset_position_state()
        self._exit_pending = False
