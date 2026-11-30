from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "risotto"


class PineRsi:
    """Calculate Pine v4 RSI with Wilder smoothing and an SMA seed."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("RSI period must be positive")
        self.period = period
        self.reset()

    def reset(self) -> None:
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        """Return the current RSI, or ``None`` while its seed is incomplete."""
        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = (
                self._average_gain * (self.period - 1) + gain
            ) / self.period
            self._average_loss = (
                self._average_loss * (self.period - 1) + loss
            ) / self.period
        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class OttState:
    """Preserve the recursive variable average and OTT stop state."""

    def __init__(self, length: int, percent: float) -> None:
        if length <= 0:
            raise ValueError("OTT length must be positive")
        if percent < 0.0:
            raise ValueError("OTT percent must be non-negative")
        self.length = length
        self.percent = percent
        self.reset()

    def reset(self) -> None:
        self._previous_source: float | None = None
        self._up_moves: deque[float] = deque(maxlen=9)
        self._down_moves: deque[float] = deque(maxlen=9)
        self._variable_average = 0.0
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1

    def update(self, source: float | None) -> tuple[float, float]:
        """Return ``(variable_average, optimized_trend_tracker)``."""
        up_move = 0.0
        down_move = 0.0
        if source is not None and self._previous_source is not None:
            up_move = max(source - self._previous_source, 0.0)
            down_move = max(self._previous_source - source, 0.0)
        self._up_moves.append(up_move)
        self._down_moves.append(down_move)
        up_sum = sum(self._up_moves)
        down_sum = sum(self._down_moves)
        denominator = up_sum + down_sum
        cmo = (up_sum - down_sum) / denominator if denominator else 0.0
        alpha = 2.0 / (self.length + 1.0)
        weight = alpha * abs(cmo)
        source_term = weight * source if source is not None else 0.0
        self._variable_average = (
            source_term + (1.0 - weight) * self._variable_average
        )

        difference = self._variable_average * self.percent * 0.01
        raw_long_stop = self._variable_average - difference
        raw_short_stop = self._variable_average + difference
        previous_long_stop = (
            self._long_stop if self._long_stop is not None else raw_long_stop
        )
        previous_short_stop = (
            self._short_stop if self._short_stop is not None else raw_short_stop
        )
        long_stop = raw_long_stop
        short_stop = raw_short_stop
        if self._variable_average > previous_long_stop:
            long_stop = max(raw_long_stop, previous_long_stop)
        if self._variable_average < previous_short_stop:
            short_stop = min(raw_short_stop, previous_short_stop)
        if self._direction == -1 and self._variable_average > previous_short_stop:
            self._direction = 1
        elif self._direction == 1 and self._variable_average < previous_long_stop:
            self._direction = -1
        moving_stop = long_stop if self._direction == 1 else short_stop
        if self._variable_average > moving_stop:
            ott = moving_stop * (200.0 + self.percent) / 200.0
        else:
            ott = moving_stop * (200.0 - self.percent) / 200.0

        self._previous_source = source
        self._long_stop = long_stop
        self._short_stop = short_stop
        return self._variable_average, ott


class RisottoSignal:
    """Reproduce the nested RSI OTT calculation and two-bar cross signals."""

    def __init__(
        self,
        rsi_period: int,
        risotto_period: int,
        risotto_percent: float,
    ) -> None:
        self.rsi_period = rsi_period
        self.risotto_period = risotto_period
        self.risotto_percent = risotto_percent
        self.reset()

    def reset(self) -> None:
        self._rsi = PineRsi(self.rsi_period)
        self._rsi_ott = OttState(self.risotto_period, 1.0)
        self._risotto = OttState(2, self.risotto_percent)
        self._risotto_history: deque[float] = deque(maxlen=3)
        self._previous_left: float | None = None
        self._previous_delayed: float | None = None

    def update(self, close: float) -> int:
        """Return ``1`` for a long cross, ``-1`` for a short cross, else ``0``."""
        rsi = self._rsi.update(close)
        variable_rsi, _ = self._rsi_ott.update(rsi)
        left = variable_rsi + 1000.0
        _, risotto = self._risotto.update(left)
        self._risotto_history.append(risotto)
        delayed = (
            self._risotto_history[0]
            if len(self._risotto_history) == self._risotto_history.maxlen
            else None
        )

        signal = 0
        if (
            delayed is not None
            and self._previous_left is not None
            and self._previous_delayed is not None
        ):
            if left > delayed and self._previous_left <= self._previous_delayed:
                signal = 1
            elif left < delayed and self._previous_left >= self._previous_delayed:
                signal = -1
        self._previous_left = left
        self._previous_delayed = delayed
        return signal


class RisottoStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 363847."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 100
    risotto_period: PositiveInt = 50
    risotto_percent: float = 0.2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class RisottoStrategy(Strategy):
    """Bidirectional one-minute RISOTTO strategy with source-style reversals.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot; the legacy fixed 1-unit
    ``quantity`` maps to ``order_fraction`` at the benchmark-window median close. The
    source reverses with one order sized to the open quantity plus the base size; V3
    closes reduce-only first and opens the new side only in ``on_position_closed`` once
    flat with nothing pending. The source has no loss exit, so ``stop_loss_pct`` closes
    when a completed bar breaches that distance from the actual average entry (also after
    a restart); a net position without a strategy position record is closed. Risk exits
    cancel open orders and latch reduce-only closes until actually flat with nothing
    pending (no entry on that path).
    """

    def __init__(self, config: RisottoStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.risotto_percent < 0.0:
            raise ValueError("RISOTTO percent must be non-negative")
        self.instrument: Instrument | None = None
        self.signal = RisottoSignal(
            config.rsi_period,
            config.risotto_period,
            config.risotto_percent,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self.signal.update(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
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
        if bar.ts_event < self.config.trade_start_ns or signal == 0:
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if (is_long and side == OrderSide.BUY) or (is_short and side == OrderSide.SELL):
            return
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self._flip(side, bar.close.as_double())
        else:
            self._submit_entry(side, bar.close.as_double())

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
        self._submit_entry(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit a managed-size market entry while flat."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
