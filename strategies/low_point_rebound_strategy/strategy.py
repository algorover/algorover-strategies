from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "low-point-rebound-strategy"

class WilderRsi:
    """Calculate RSI with Wilder's moving-average initialization and updates."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.reset()

    def update(self, close: float) -> float | None:
        """Consume one close and return RSI once enough price changes exist."""
        if close <= 0.0:
            raise ValueError("close must be positive")
        if self._previous is None:
            self._previous = close
            return None

        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return None
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period

        if self._average_loss == 0.0:
            return 50.0 if self._average_gain == 0.0 else 100.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        """Clear all accumulated closes and averages."""
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None


def entry_signal(close: float, prior_lows: list[float], low_lookback: int) -> bool:
    """Return whether close is below the lowest low of the preceding bars."""
    if close <= 0.0 or low_lookback <= 0 or len(prior_lows) < low_lookback:
        return False
    window = prior_lows[-low_lookback:]
    return close < min(window)


def position_action(
    *,
    has_long_position: bool,
    entry_ready: bool,
    rsi_value: float | None,
    rsi_upper: float,
    held_bars: int,
    max_hold_bars: int,
) -> str | None:
    """Return ``enter_long``, ``exit``, or ``None`` for a completed bar."""
    if has_long_position:
        if (rsi_value is not None and rsi_value > rsi_upper) or held_bars >= max_hold_bars:
            return "exit"
        return None
    return "enter_long" if entry_ready else None


class LowPointReboundStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the prior-low rebound strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    low_lookback: PositiveInt = 5
    rsi_period: PositiveInt = 2
    rsi_upper: PositiveFloat = 50.0
    max_hold_bars: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class LowPointReboundStrategy(Strategy):
    """Buy below the prior low window and use RSI or elapsed bars to exit.

    The entry comparison uses only preceding lows. The RSI includes the current
    completed close, matching the source bar semantics. Orders are market
    orders submitted after the completed-bar decision.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (the legacy fixed one-contract
    size maps to ``order_fraction``). A V3 loss exit closes the long when a completed
    bar low reaches ``stop_loss_pct`` below the actual average entry price of the
    cached position (restart-safe); it cancels open orders and closes reduce-only
    through a persistent latch until actually flat with nothing pending, with no
    entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill stop loss
    and exit latch.
    """

    def __init__(self, config: LowPointReboundStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self._prior_lows: deque[float] = deque(maxlen=config.low_lookback)
        self._rsi = WilderRsi(config.rsi_period)
        self._held_bars = 0
        self._exit_pending = False

    def _validate_config(self) -> None:
        config = self.config
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if self.config.rsi_upper >= 100.0:
            raise ValueError("rsi_upper must be less than 100")
        required_bars = max(self.config.low_lookback, self.config.rsi_period + 1)
        required = self.config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            self._update_series(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        entry_ready = entry_signal(close, list(self._prior_lows), self.config.low_lookback)
        rsi_value = self._rsi.update(close)
        self._prior_lows.append(bar.low.as_double())

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._held_bars += 1
        elif not self._has_pending_orders():
            self._held_bars = 0

        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if self._has_pending_orders():
            return

        action = position_action(
            has_long_position=is_long,
            entry_ready=entry_ready,
            rsi_value=rsi_value,
            rsi_upper=float(self.config.rsi_upper),
            held_bars=self._held_bars,
            max_hold_bars=self.config.max_hold_bars,
        )
        if action == "exit":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._held_bars = 0
        elif action == "enter_long":
            self._enter_long(close)

    def _stop_hit(self, low: float) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._held_bars = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _update_series(self, bar: Bar) -> None:
        self._rsi.update(bar.close.as_double())
        self._prior_lows.append(bar.low.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._held_bars = 0
        self.submit_order(order)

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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._prior_lows.clear()
        self._rsi.reset()
        self._held_bars = 0
        self._exit_pending = False
