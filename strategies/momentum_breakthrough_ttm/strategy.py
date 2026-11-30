"""FMZ Momentum Breakthrough TTM signals and NautilusTrader adapter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite
from math import sqrt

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


def linear_regression_last(values: list[float]) -> float:
    """Return the least-squares fitted value at the final series index."""

    if len(values) < 2 or any(not isfinite(value) for value in values):
        raise ValueError("values must contain at least two finite numbers")
    count = len(values)
    mean_x = (count - 1) / 2.0
    mean_y = sum(values) / count
    variance_x = sum((index - mean_x) ** 2 for index in range(count))
    covariance = sum(
        (index - mean_x) * (value - mean_y)
        for index, value in enumerate(values)
    )
    return mean_y + covariance / variance_x * ((count - 1) - mean_x)


def population_std(values: list[float]) -> float:
    """Return the population standard deviation used by Pine ``stdev``."""

    if not values or any(not isfinite(value) for value in values):
        raise ValueError("values must contain finite numbers")
    mean = sum(values) / len(values)
    return sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def breakout_condition(
    *,
    rsi: float,
    bbi: float,
    oscillator: float,
    expanded: bool,
) -> tuple[bool, bool]:
    """Return the FMZ long and short level conditions in source order."""

    long_condition = (
        rsi > 50.5
        and rsi < 70.0
        and bbi > 0.15
        and oscillator > 0.001
        and expanded
    )
    short_condition = (
        rsi < 49.5
        and rsi > 30.0
        and bbi < -0.15
        and oscillator < -0.001
        and expanded
    )
    return long_condition, short_condition


class _SeededAverage:
    """Pine-compatible EMA/RMA seeded with an initial simple average."""

    def __init__(self, period: int, alpha: float) -> None:
        self.period = period
        self.alpha = alpha
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


@dataclass(frozen=True)
class SignalEvent:
    """Completed-bar actions returned by ``MomentumBreakthroughTtmState.update``."""

    enter_long: bool = False
    enter_short: bool = False
    close_long: bool = False
    close_short: bool = False


class MomentumBreakthroughTtmState:
    """Calculate the source indicators and five-bar signal lifecycle."""

    def __init__(
        self,
        *,
        ttm_length: int,
        bb_length: int,
        bb_multiplier: float,
        rsi_period: int = 30,
    ) -> None:
        self.ttm_length = ttm_length
        self.bb_length = bb_length
        self.bb_multiplier = bb_multiplier
        self.rsi_period = rsi_period
        self.closes: deque[float] = deque(maxlen=max(ttm_length, bb_length))
        self.highs: deque[float] = deque(maxlen=ttm_length)
        self.lows: deque[float] = deque(maxlen=ttm_length)
        self.oscillator_inputs: deque[float] = deque(maxlen=ttm_length)
        self.long_pulses: deque[bool] = deque(maxlen=6)
        self.short_pulses: deque[bool] = deque(maxlen=6)
        self.close_ema = _SeededAverage(ttm_length, 2.0 / (ttm_length + 1.0))
        self.tr_ema = _SeededAverage(ttm_length, 2.0 / (ttm_length + 1.0))
        self.up_rma = _SeededAverage(rsi_period, 1.0 / rsi_period)
        self.down_rma = _SeededAverage(rsi_period, 1.0 / rsi_period)
        self.previous_close: float | None = None
        self.previous_bbr: float | None = None
        self.previous_long_condition = False
        self.previous_short_condition = False
        self.last_bar_key: object | None = None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        bar_key: object,
    ) -> SignalEvent | None:
        """Accept one unique completed bar and return its four source actions."""

        if bar_key == self.last_bar_key:
            return None
        if not all(isfinite(value) for value in (high, low, close)) or low > high:
            raise ValueError("bar prices must be finite and high must be at least low")

        previous_close = self.previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
            change = close - previous_close
            self.up_rma.update(max(change, 0.0))
            self.down_rma.update(max(-change, 0.0))

        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)
        close_ema = self.close_ema.update(close)
        tr_ema = self.tr_ema.update(true_range)
        self.previous_close = close
        self.last_bar_key = bar_key

        oscillator: float | None = None
        expanded = False
        if len(self.highs) == self.ttm_length:
            ttm_closes = list(self.closes)[-self.ttm_length :]
            range_midpoint = (max(self.highs) + min(self.lows)) / 2.0
            close_sma = sum(ttm_closes) / self.ttm_length
            self.oscillator_inputs.append(close - (range_midpoint + close_sma) / 2.0)
            if len(self.oscillator_inputs) == self.ttm_length:
                oscillator = linear_regression_last(list(self.oscillator_inputs))
            assert close_ema is not None and tr_ema is not None
            ttm_upper = close_sma + 2.0 * population_std(ttm_closes)
            keltner_upper = close_ema + tr_ema
            expanded = ttm_upper - keltner_upper >= 0.0

        bbi: float | None = None
        if len(self.closes) >= self.bb_length:
            bb_closes = list(self.closes)[-self.bb_length :]
            basis = sum(bb_closes) / self.bb_length
            deviation = self.bb_multiplier * population_std(bb_closes)
            upper = basis + deviation
            lower = basis - deviation
            width = upper - lower
            if close > upper and width > 0.0:
                bbr = ((close - upper) / width) / 10.0
            elif close < lower and width > 0.0:
                bbr = ((close - lower) / width) / 10.0
            else:
                bbr = 0.05
            if self.previous_bbr is not None:
                bbi = bbr - self.previous_bbr
            self.previous_bbr = bbr

        rsi: float | None = None
        if self.up_rma.value is not None and self.down_rma.value is not None:
            if self.down_rma.value == 0.0:
                rsi = 100.0
            elif self.up_rma.value == 0.0:
                rsi = 0.0
            else:
                ratio = self.up_rma.value / self.down_rma.value
                rsi = 100.0 - 100.0 / (1.0 + ratio)

        long_condition = False
        short_condition = False
        if rsi is not None and bbi is not None and oscillator is not None:
            long_condition, short_condition = breakout_condition(
                rsi=rsi,
                bbi=bbi,
                oscillator=oscillator,
                expanded=expanded,
            )
        enter_long = long_condition and not self.previous_long_condition
        enter_short = short_condition and not self.previous_short_condition
        self.previous_long_condition = long_condition
        self.previous_short_condition = short_condition
        self.long_pulses.append(enter_long)
        self.short_pulses.append(enter_short)
        return SignalEvent(
            enter_long=enter_long,
            enter_short=enter_short,
            close_long=len(self.long_pulses) == 6 and self.long_pulses[0],
            close_short=len(self.short_pulses) == 6 and self.short_pulses[0],
        )


STRATEGY_SLUG = "momentum-breakthrough-ttm"
# Pulses need a false bar between them and each pulse closes the side five bars
# later, so at most three same-side pulses (bars t, t+2, t+4) are open at once.
MAX_SOURCE_LEGS = 3


class MomentumBreakthroughTtmConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ inputs and fixed rules."""

    instrument_id: InstrumentId
    bar_type: BarType
    ttm_length: PositiveInt = 20
    bb_length: PositiveInt = 50
    bb_multiplier: PositiveFloat = 0.2
    alert_level: PositiveFloat = 0.1
    impulse_level: PositiveFloat = 0.75
    show_range: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 51
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.022008


class MomentumBreakthroughTtm(Strategy):
    """Trade FMZ TTM/RSI/BB pulses and close each direction after five bars.

    Strategy Refactor V3: the source fixed ``trade_size`` of one unit per pulse is
    replaced by one shared managed capital-fraction decision per pulse with the
    Runtime exposure snapshot (``order_fraction`` maps one HYPE at the
    benchmark-window median daily close). Same-side pulses still add a leg as in
    the port; the source timing bounds them to ``MAX_SOURCE_LEGS`` and each leg
    counts the open gross and reserved exposure. A reversal closes reduce-only
    first and opens the opposite unit only once ``on_position_closed`` proves the
    account flat with nothing pending (same bar only). An added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending. A net
    position without a strategy position record (for example after a restart) is
    closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed per-leg sizing,
    close-then-open reversal, stop_loss_pct loss exit and exit latch;
    ``trade_size`` removed.
    """

    def __init__(self, config: MomentumBreakthroughTtmConfig) -> None:
        super().__init__(config)
        for field in (
            "ttm_length",
            "bb_length",
            "bb_multiplier",
            "alert_level",
            "impulse_level",
            "warmup_days",
        ):
            value = getattr(config, field)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")
        required_bars = max(config.bb_length + 1, 31, 2 * config.ttm_length - 1)
        required_warmup = config.bar_type.spec.timedelta * required_bars
        if timedelta(days=config.warmup_days) < required_warmup:
            raise ValueError(f"warmup_days must cover at least {required_warmup}")
        if config.order_fraction * MAX_SOURCE_LEGS > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x MAX_SOURCE_LEGS exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._state = MomentumBreakthroughTtmState(
            ttm_length=config.ttm_length,
            bb_length=config.bb_length,
            bb_multiplier=config.bb_multiplier,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        event = self._update_state(bar)
        self._trade(bar, event)

    def _trade(self, bar: Bar, event: SignalEvent | None) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if event is None or self._has_pending():
            return
        if event.close_long and is_long:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if event.close_short and is_short:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if event.enter_short:
            side = OrderSide.SELL
        elif event.enter_long:
            side = OrderSide.BUY
        else:
            return
        close = bar.close.as_double()
        reversing = (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long)
        if reversing:
            # Pine strategy.entry reverses the open direction before adding its unit.
            self._reverse(side, close)
        else:
            # A same-side pulse adds one leg, as in the port (bounded by MAX_SOURCE_LEGS timing).
            self._enter(side, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the current net position; the opposite entry waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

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
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Missing strategy position record (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _update_state(self, bar: Bar) -> SignalEvent | None:
        return self._state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            bar_key=bar.ts_event,
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._state = MomentumBreakthroughTtmState(
            ttm_length=self.config.ttm_length,
            bb_length=self.config.bb_length,
            bb_multiplier=self.config.bb_multiplier,
        )
