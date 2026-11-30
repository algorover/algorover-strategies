from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-triple-exponential-indicator-trading-strategy"


class DualMovingAverageTripleExponentialIndicatorTradingStrategyConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    """Configuration preserving the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    smooth_k: PositiveInt = 6
    smooth_d: PositiveInt = 6
    rsi_period: PositiveInt = 28
    stoch_period: PositiveInt = 28
    ema_fast_period: PositiveInt = 50
    ema_mid_period: PositiveInt = 100
    ema_slow_period: PositiveInt = 200
    oversold_level: PositiveFloat = 23.0
    overbought_level: PositiveFloat = 77.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class DualMovingAverageTripleExponentialIndicatorTradingStrategy(Strategy):
    """Trade Stochastic RSI crosses only when the three EMAs are aligned.

    Entries, exits and crossover direction match the Pine source. The source
    ``strategy.percent_of_equity`` 10 maps to managed ``order_fraction`` 0.1 of
    ``initial_capital x leverage`` through the shared capital-fraction decision with the
    Runtime exposure snapshot (no account balance reads). An opposite entry closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(
        self,
        config: DualMovingAverageTripleExponentialIndicatorTradingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be below overbought_level")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not (
            config.ema_fast_period < config.ema_mid_period < config.ema_slow_period
        ):
            raise ValueError("EMA periods must be strictly increasing")

        self.instrument: Instrument | None = None
        self._ema_fast: float | None = None
        self._ema_mid: float | None = None
        self._ema_slow: float | None = None
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        rsi_history_size = config.stoch_period + config.smooth_k + config.smooth_d + 2
        self._rsi_values: deque[float] = deque(maxlen=rsi_history_size)
        self._raw_stoch_values: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d + 1)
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        if trade:
            # A deferred flip entry belongs to the bar that produced it only.
            self._deferred_entry = None
            if self._risk_exit(bar.high.as_double(), bar.low.as_double()):
                # Indicators still advance; no entry or signal exit on a latched bar.
                self._update_indicators(bar.close.as_double())
                return
        previous_emas = (self._ema_fast, self._ema_mid, self._ema_slow)
        previous_k = self._k_values[-1] if self._k_values else None
        previous_d = self._current_d()
        close = bar.close.as_double()
        self._update_indicators(close)
        current_emas = (self._ema_fast, self._ema_mid, self._ema_slow)
        current_k = self._k_values[-1] if self._k_values else None
        current_d = self._current_d()

        if (
            not trade
            or any(value is None for value in previous_emas + current_emas)
            or previous_k is None
            or previous_d is None
            or current_k is None
            or current_d is None
        ):
            return

        entry_direction, close_long, close_short = self._signal_events(
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            previous_emas=previous_emas,  # type: ignore[arg-type]
            current_emas=current_emas,  # type: ignore[arg-type]
            previous_k=previous_k,
            previous_d=previous_d,
            current_k=current_k,
            current_d=current_d,
        )
        self._apply_events(entry_direction, close_long, close_short, close)

    def _update_indicators(self, close: float) -> None:
        self._ema_fast = self._next_ema(
            self._ema_fast,
            close,
            self.config.ema_fast_period,
        )
        self._ema_mid = self._next_ema(
            self._ema_mid,
            close,
            self.config.ema_mid_period,
        )
        self._ema_slow = self._next_ema(
            self._ema_slow,
            close,
            self.config.ema_slow_period,
        )

        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.config.rsi_period:
                return
            self._average_gain = sum(self._seed_gains) / self.config.rsi_period
            self._average_loss = sum(self._seed_losses) / self.config.rsi_period
        else:
            period = self.config.rsi_period
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period

        if self._average_loss == 0.0:
            rsi = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            ratio = self._average_gain / self._average_loss
            rsi = 100.0 - 100.0 / (1.0 + ratio)
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.config.stoch_period:
            return
        window = list(self._rsi_values)[-self.config.stoch_period :]
        lowest, highest = min(window), max(window)
        raw_stoch = 0.0 if highest == lowest else 100.0 * (window[-1] - lowest) / (highest - lowest)
        self._raw_stoch_values.append(raw_stoch)
        if len(self._raw_stoch_values) == self.config.smooth_k:
            self._k_values.append(sum(self._raw_stoch_values) / self.config.smooth_k)

    @staticmethod
    def _next_ema(previous: float | None, value: float, period: int) -> float:
        """Return the next recursive EMA value for one completed source bar."""
        alpha = 2.0 / (period + 1.0)
        return value if previous is None else alpha * value + (1.0 - alpha) * previous

    def _current_d(self) -> float | None:
        if len(self._k_values) < self.config.smooth_d:
            return None
        values = list(self._k_values)[-self.config.smooth_d :]
        return sum(values) / self.config.smooth_d

    def _signal_events(
        self,
        *,
        low: float,
        high: float,
        previous_emas: tuple[float, float, float],
        current_emas: tuple[float, float, float],
        previous_k: float,
        previous_d: float,
        current_k: float,
        current_d: float,
    ) -> tuple[int, bool, bool]:
        """Return entry direction, long-exit flag, and short-exit flag."""
        previous_fast, previous_mid, _ = previous_emas
        fast, mid, slow = current_emas
        stoch_cross_up = previous_k <= previous_d and current_k > current_d
        stoch_cross_down = previous_k >= previous_d and current_k < current_d
        ema_cross_up = previous_fast <= previous_mid and fast > mid
        ema_cross_down = previous_fast >= previous_mid and fast < mid
        long_entry = (
            stoch_cross_up
            and current_k <= self.config.oversold_level
            and fast > mid > slow
            and low > slow
        )
        short_entry = (
            stoch_cross_down
            and current_k >= self.config.overbought_level
            and fast < mid < slow
            and high < slow
        )
        entry_direction = 1 if long_entry else -1 if short_entry else 0
        close_long = (stoch_cross_down and current_k <= self.config.overbought_level) or ema_cross_down
        close_short = (stoch_cross_up and current_k >= self.config.oversold_level) or ema_cross_up
        return entry_direction, close_long, close_short

    def _apply_events(
        self,
        entry_direction: int,
        close_long: bool,
        close_short: bool,
        price: float,
    ) -> None:
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long and close_long) or (is_short and close_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if entry_direction == 0:
            return
        if (entry_direction > 0 and is_long) or (entry_direction < 0 and is_short):
            return
        side = OrderSide.BUY if entry_direction > 0 else OrderSide.SELL
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _risk_exit(self, high: float, low: float) -> bool:
        """Return True while the loss exit latch owns this bar."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if not (self._exit_pending or stop_hit):
            return False
        return self._latch_exit(in_position)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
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
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_fast = None
        self._ema_mid = None
        self._ema_slow = None
        self._previous_close = None
        self._average_gain = None
        self._average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi_values.clear()
        self._raw_stoch_values.clear()
        self._k_values.clear()
