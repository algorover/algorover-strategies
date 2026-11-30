from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "reversal-money-flow-combo"


class ReversalMoneyFlowComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    reversal_level: PositiveFloat = 50.0
    money_flow_fast: PositiveInt = 3
    money_flow_slow: PositiveInt = 10
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class _SignalState:
    """Incrementally reproduce the two sticky Pine signal components."""

    def __init__(
        self,
        reversal_length: int,
        k_smoothing: int,
        d_length: int,
        reversal_level: float,
        money_flow_fast: int,
        money_flow_slow: int,
    ) -> None:
        self.reversal_length = reversal_length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.reversal_level = reversal_level
        self.money_flow_fast = money_flow_fast
        self.money_flow_slow = money_flow_slow
        self.flow_max_length = max(money_flow_fast, money_flow_slow)
        self.flow_min_length = min(money_flow_fast, money_flow_slow)
        self.highs: deque[float] = deque(maxlen=reversal_length)
        self.lows: deque[float] = deque(maxlen=reversal_length)
        self.closes: deque[float] = deque(maxlen=3)
        self.raw_stoch: deque[float] = deque(maxlen=k_smoothing)
        self.fast_stoch: deque[float] = deque(maxlen=d_length)
        self.flow_max_values: deque[float] = deque(maxlen=self.flow_max_length)
        self.flow_min_values: deque[float] = deque(maxlen=self.flow_min_length)
        self.ema_max_seed: deque[float] = deque(maxlen=self.flow_max_length)
        self.ema_min_seed: deque[float] = deque(maxlen=self.flow_min_length)
        self.ema_max: float | None = None
        self.ema_min: float | None = None
        self.reversal_position = 0
        self.flow_position = 0

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> int:
        """Return 1, -1, or 0 after processing one completed bar."""
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        fast_value: float | None = None
        slow_value: float | None = None
        if len(self.highs) == self.reversal_length:
            price_range = max(self.highs) - min(self.lows)
            if price_range > 0.0:
                raw = 100.0 * (close - min(self.lows)) / price_range
                self.raw_stoch.append(raw)
            if price_range > 0.0 and len(self.raw_stoch) == self.k_smoothing:
                fast_value = sum(self.raw_stoch) / self.k_smoothing
                self.fast_stoch.append(fast_value)
                if len(self.fast_stoch) == self.d_length:
                    slow_value = sum(self.fast_stoch) / self.d_length

        if fast_value is not None and slow_value is not None and len(self.closes) == 3:
            two_bars_ago, previous, current = self.closes
            if (
                two_bars_ago < previous
                and current > previous
                and fast_value < slow_value
                and fast_value > self.reversal_level
            ):
                self.reversal_position = 1
            elif (
                two_bars_ago > previous
                and current < previous
                and fast_value > slow_value
                and fast_value < self.reversal_level
            ):
                self.reversal_position = -1

        flow = 0.0
        if high > low and volume > 0.0:
            flow = (close - open_price) / (high - low) * volume
        self.flow_max_values.append(flow)
        self.flow_min_values.append(flow)
        if len(self.flow_max_values) == self.flow_max_length:
            self.ema_max = self._ema(
                self.ema_max,
                self.ema_max_seed,
                sum(self.flow_max_values),
                self.flow_max_length,
            )
        if len(self.flow_min_values) == self.flow_min_length:
            self.ema_min = self._ema(
                self.ema_min,
                self.ema_min_seed,
                sum(self.flow_min_values),
                self.flow_min_length,
            )
        if self.ema_max is not None and self.ema_min is not None:
            result = self.ema_max - self.ema_min
            if result > 0.0:
                self.flow_position = 1
            elif result < 0.0:
                self.flow_position = -1

        if self.reversal_position == 1 and self.flow_position == 1:
            return 1
        if self.reversal_position == -1 and self.flow_position == -1:
            return -1
        return 0

    @staticmethod
    def _ema(
        previous: float | None,
        seed: deque[float],
        value: float,
        length: int,
    ) -> float | None:
        if previous is None:
            seed.append(value)
            if len(seed) < length:
                return None
            return sum(seed) / length
        alpha = 2.0 / (length + 1.0)
        return previous + alpha * (value - previous)


class ReversalMoneyFlowCombo(Strategy):
    """Combine the FMZ 123 reversal stance with its money-flow stance.

    A position is held only while both sticky component signals agree. A neutral
    combined signal closes the current position, matching Pine ``close_all``.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. Openings are sized by the shared
      capital-fraction decision against the Runtime exposure snapshot (legacy
      ``notional_fraction`` 0.3 = ``leverage`` x ``order_fraction``). The source has
      no stop-loss, so a ``stop_loss_pct`` stop from the actual average entry price is
      checked on completed bars; a breach cancels open orders and closes reduce-only
      through a persistent latch until flat with nothing pending. Flips close first
      and open only after ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: ReversalMoneyFlowComboConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = self._new_signal_state()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_state(self) -> _SignalState:
        return _SignalState(
            reversal_length=int(self.config.reversal_length),
            k_smoothing=int(self.config.k_smoothing),
            d_length=int(self.config.d_length),
            reversal_level=float(self.config.reversal_level),
            money_flow_fast=int(self.config.money_flow_fast),
            money_flow_slow=int(self.config.money_flow_slow),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        if self.config.trade_reverse:
            signal = -signal
        self._apply_direction(
            signal, bar.high.as_double(), bar.low.as_double(), bar.close.as_double(),
        )

    # --- Strategy Refactor V3 managed execution ---------------------------------------

    def _apply_direction(
        self, desired: int | None, high: float, low: float, close: float,
    ) -> None:
        """Run the loss exit and latch, then converge on ``desired``.

        ``desired`` is 1 (long), -1 (short), 0 (flat) or ``None`` (hold). Flips close
        reduce-only first and defer the new entry until ``on_position_closed`` proves the
        account flat with nothing pending; the new side is never sized while the old one
        is open.
        """
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if desired is None or self._has_pending():
            return
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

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

        Returns True while the exit is still in progress; no entry happens on this path.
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
        """Percent loss exit from the actual average fill; restart-safe (read from cache)."""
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
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = self._new_signal_state()
        self._exit_pending = False
        self._deferred_entry = None
