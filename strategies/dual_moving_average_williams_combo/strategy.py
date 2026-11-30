from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Deque

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-williams-combo"


class DualMovingAverageWilliamsComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    slow_length: PositiveInt = 34
    fast_length: PositiveInt = 5
    ma_length: PositiveInt = 15
    ema_length: PositiveInt = 15
    wma_length: PositiveInt = 15
    use_wma: bool = True
    use_sma: bool = False
    use_ema: bool = False
    reverse: bool = False
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.767


class _Sma:
    def __init__(self, length: int) -> None:
        self.values: Deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.values.maxlen:
            return None
        return sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()


class _Wma(_Sma):
    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.values.maxlen:
            return None
        denominator = len(self.values) * (len(self.values) + 1) / 2
        return sum(weight * item for weight, item in enumerate(self.values, 1)) / denominator


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.seed = _Sma(length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = self.seed.update(value)
            return self.value
        alpha = 2.0 / (self.length + 1)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.reset()
        self.value = None


class _SignalEngine:
    """Evaluate the two persistent Pine signal states on completed bars."""

    def __init__(self, config: DualMovingAverageWilliamsComboConfig) -> None:
        self.config = config
        self.highs: Deque[float] = deque(maxlen=int(config.stochastic_length))
        self.lows: Deque[float] = deque(maxlen=int(config.stochastic_length))
        self.closes: Deque[float] = deque(maxlen=3)
        self.k_sma = _Sma(int(config.k_smoothing))
        self.d_sma = _Sma(int(config.d_length))
        self.fast_hl2_sma = _Sma(int(config.fast_length))
        self.slow_hl2_sma = _Sma(int(config.slow_length))
        self.acceleration_sma = _Sma(int(config.fast_length))
        self.signal_wma = _Wma(int(config.wma_length))
        self.signal_sma = _Sma(int(config.ma_length))
        self.signal_ema = _Ema(int(config.ema_length))
        self.signal_values: Deque[float] = deque(maxlen=3)
        self.reversal_state = 0
        self.williams_state = 0

    @staticmethod
    def reversal_transition(
        close_two: float,
        close_one: float,
        close: float,
        fast_k: float,
        slow_d: float,
        level: float,
        previous: int,
    ) -> int:
        if close_two < close_one and close > close_one and fast_k < slow_d and fast_k > level:
            return 1
        if close_two > close_one and close < close_one and fast_k > slow_d and fast_k < level:
            return -1
        return previous

    @staticmethod
    def williams_transition(signal_two: float, signal_one: float, previous: int) -> int:
        if signal_two < 0.0 and signal_one > 0.0:
            return 1
        if signal_two > 0.0 and signal_one < 0.0:
            return -1
        return previous

    @staticmethod
    def combine(reversal_state: int, williams_state: int, reverse: bool) -> int:
        signal = reversal_state if reversal_state == williams_state else 0
        return -signal if reverse else signal

    def update(self, high: float, low: float, close: float) -> int:
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        if len(self.highs) == self.highs.maxlen:
            lowest = min(self.lows)
            span = max(self.highs) - lowest
            stochastic = 0.0 if span == 0.0 else 100.0 * (close - lowest) / span
            fast_k = self.k_sma.update(stochastic)
            if fast_k is not None:
                slow_d = self.d_sma.update(fast_k)
                if slow_d is not None and len(self.closes) == 3:
                    self.reversal_state = self.reversal_transition(
                        self.closes[0],
                        self.closes[1],
                        self.closes[2],
                        fast_k,
                        slow_d,
                        float(self.config.level),
                        self.reversal_state,
                    )

        hl2 = (high + low) / 2.0
        fast_hl2 = self.fast_hl2_sma.update(hl2)
        slow_hl2 = self.slow_hl2_sma.update(hl2)
        if fast_hl2 is not None and slow_hl2 is not None:
            difference = fast_hl2 - slow_hl2
            difference_sma = self.acceleration_sma.update(difference)
            if difference_sma is not None:
                acceleration = difference - difference_sma
                wma = self.signal_wma.update(acceleration)
                sma = self.signal_sma.update(acceleration)
                ema = self.signal_ema.update(acceleration)
                selected = wma if self.config.use_wma else sma if self.config.use_sma else ema if self.config.use_ema else None
                if selected is not None:
                    self.signal_values.append(selected)
                    if len(self.signal_values) == 3:
                        self.williams_state = self.williams_transition(
                            self.signal_values[0],
                            self.signal_values[1],
                            self.williams_state,
                        )

        return self.combine(self.reversal_state, self.williams_state, self.config.reverse)

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.k_sma.reset()
        self.d_sma.reset()
        self.fast_hl2_sma.reset()
        self.slow_hl2_sma.reset()
        self.acceleration_sma.reset()
        self.signal_wma.reset()
        self.signal_sma.reset()
        self.signal_ema.reset()
        self.signal_values.clear()
        self.reversal_state = 0
        self.williams_state = 0


class DualMovingAverageWilliamsCombo(Strategy):
    """Port FMZ 440728 with its persistent component states and flat intersection.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A combined-state reversal closes the position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; the stopped side is not re-entered until the combined state leaves
    that side.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replacing the fixed
    1-contract order_quantity, close-then-open flip, stop_loss_pct loss exit, exit latch
    and same-side re-entry block after a stop.
    """

    def __init__(self, config: DualMovingAverageWilliamsComboConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(config)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_signal = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_signal = 1 if is_long else -1
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if self._blocked_signal and signal != self._blocked_signal:
            self._blocked_signal = 0
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._blocked_signal:
            # Same side as the stopped position: wait until the combined state leaves it.
            return

        close = bar.close.as_double()
        if signal == 1 and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif signal == -1 and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> int:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_signal = 0
