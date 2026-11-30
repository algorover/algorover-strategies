"""Pretty Good Oscillator calculations and signal rules."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PrettyGoodOscillator:
    """Incrementally calculate PGO from completed OHLC bars."""

    def __init__(self, period: int) -> None:
        if isinstance(period, bool) or not isinstance(period, int) or period < 4:
            raise ValueError("period must be an integer of at least 4")
        self.period = period
        self.closes: deque[float] = deque(maxlen=period)
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.previous_close: float | None = None
        self.atr: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Consume one completed bar and return PGO after warm-up."""
        if not all(math.isfinite(value) for value in (high, low, close)):
            raise ValueError("bar values must be finite")
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        high, low, close = float(high), float(low), float(close)
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        self.closes.append(close)
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) == self.period:
                self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (
                (self.period - 1) * self.atr + true_range
            ) / self.period
        if len(self.closes) < self.period or self.atr is None:
            return None
        if self.atr == 0.0:
            return 0.0
        return (close - sum(self.closes) / self.period) / self.atr

    def reset(self) -> None:
        self.closes.clear()
        self.true_ranges.clear()
        self.previous_close = None
        self.atr = None


def validate_parameters(
    pgo_period: int,
    ema_period: int,
    entry_threshold: float,
    exit_threshold: float,
    order_fraction: float,
) -> None:
    """Validate indicator periods, hysteresis thresholds, and exposure."""
    for name, period in (("pgo_period", pgo_period), ("ema_period", ema_period)):
        if isinstance(period, bool) or not isinstance(period, int) or period < 4:
            raise ValueError(f"{name} must be an integer of at least 4")
    numeric = (entry_threshold, exit_threshold, order_fraction)
    if any(isinstance(value, bool) or not math.isfinite(value) for value in numeric):
        raise ValueError("thresholds and order_fraction must be finite numbers")
    if entry_threshold <= 0.0:
        raise ValueError("entry_threshold must be positive")
    if exit_threshold < 0.0 or exit_threshold >= entry_threshold:
        raise ValueError("exit_threshold must be in [0, entry_threshold)")
    if not 0.0 < order_fraction <= 1.0:
        raise ValueError("order_fraction must be in (0, 1]")


def pgo_cross_actions(
    previous_pgo: float,
    pgo: float,
    close: float,
    ema: float,
    is_long: bool,
    is_short: bool,
    entry_threshold: float,
    exit_threshold: float,
) -> tuple[bool, str | None]:
    """Return close and entry actions for completed PGO threshold crosses."""
    long_entry = (
        previous_pgo <= entry_threshold
        and pgo > entry_threshold
        and close > ema
    )
    short_entry = (
        previous_pgo >= -entry_threshold
        and pgo < -entry_threshold
        and close < ema
    )
    if is_long:
        if short_entry:
            return True, "SHORT"
        if previous_pgo >= exit_threshold and pgo < exit_threshold:
            return True, None
        return False, None
    if is_short:
        if long_entry:
            return True, "LONG"
        if previous_pgo <= -exit_threshold and pgo > -exit_threshold:
            return True, None
        return False, None
    if long_entry:
        return False, "LONG"
    if short_entry:
        return False, "SHORT"
    return False, None


STRATEGY_SLUG = "pretty-good-oscillator-trend"


class PrettyGoodOscillatorTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pgo_period: PositiveInt = 32
    ema_period: PositiveInt = 300
    entry_threshold: PositiveFloat = 1.5
    exit_threshold: float = 0.5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.72


class PrettyGoodOscillatorTrend(Strategy):
    """Trade completed-bar PGO threshold crosses in the EMA regime.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, percent stop
    from the actual average entry with an exit latch, reduce-only reversals.
    """

    def __init__(self, config: PrettyGoodOscillatorTrendConfig) -> None:
        super().__init__(config)
        validate_parameters(
            config.pgo_period,
            config.ema_period,
            config.entry_threshold,
            config.exit_threshold,
            config.order_fraction,
        )
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.pgo = PrettyGoodOscillator(config.pgo_period)
        self.ema: float | None = None
        self.previous_pgo: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: object) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            current_pgo, _ = self._update(data)
            if current_pgo is not None:
                self.previous_pgo = current_pgo

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        prior_pgo = self.previous_pgo
        current_pgo, ema = self._update(bar)
        if current_pgo is not None:
            self.previous_pgo = current_pgo
        if self._risk_exit(bar):
            return
        if prior_pgo is None or current_pgo is None or self._has_pending():
            return
        close = bar.close.as_double()
        long = self.portfolio.is_net_long(self.config.instrument_id)
        short = self.portfolio.is_net_short(self.config.instrument_id)
        close_position, enter_direction = pgo_cross_actions(
            prior_pgo,
            current_pgo,
            close,
            ema,
            long,
            short,
            self.config.entry_threshold,
            self.config.exit_threshold,
        )
        if enter_direction is not None:
            # From flat this opens; against an open position it closes reduce-only first.
            self._reverse_to(
                OrderSide.BUY if enter_direction == "LONG" else OrderSide.SELL,
                close,
            )
        elif close_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(self, bar: Bar) -> tuple[float | None, float]:
        close = bar.close.as_double()
        if self.ema is None:
            self.ema = close
        else:
            alpha = 2.0 / (self.config.ema_period + 1.0)
            self.ema = alpha * close + (1.0 - alpha) * self.ema
        value = self.pgo.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        return value, self.ema

    def _enter(self, side: OrderSide, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(self.config.instrument_id, side, quantity))

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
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
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.pgo.reset()
        self.ema = None
        self.previous_pgo = None
