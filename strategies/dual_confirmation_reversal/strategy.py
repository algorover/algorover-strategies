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
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "dual-confirmation-reversal"


class DualConfirmationReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    reversal_k_smoothing: PositiveInt = 1
    reversal_d_length: PositiveInt = 3
    reversal_level: PositiveFloat = 50.0
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_k_smoothing: PositiveInt = 3
    stoch_d_smoothing: PositiveInt = 3
    top_band: PositiveFloat = 80.0
    low_band: PositiveFloat = 20.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class _RollingSma:
    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self._length = length

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._length:
            return None
        return sum(self._values) / self._length


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self._previous: float | None = None
        self._gains: deque[float] = deque(maxlen=length)
        self._losses: deque[float] = deque(maxlen=length)
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous is None:
            self._previous = close
            return None
        delta = close - self._previous
        self._previous = close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self._length:
                return None
            self._average_gain = sum(self._gains) / self._length
            self._average_loss = sum(self._losses) / self._length
        else:
            weight = self._length - 1
            self._average_gain = (self._average_gain * weight + gain) / self._length
            self._average_loss = (self._average_loss * weight + loss) / self._length
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else None
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


def _stochastic(values: deque[float], highs: deque[float], lows: deque[float]) -> float:
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return 0.0
    return 100.0 * (values[-1] - lowest) / (highest - lowest)


def _combine_signal(reversal: int, stoch_rsi: int, reverse: bool) -> int:
    signal = reversal if reversal == stoch_rsi else 0
    return -signal if reverse else signal


class _SignalEngine:
    def __init__(self, config: DualConfirmationReversalConfig) -> None:
        reversal_length = int(config.reversal_length)
        stoch_length = int(config.stoch_length)
        self._reversal_values: deque[float] = deque(maxlen=reversal_length)
        self._reversal_highs: deque[float] = deque(maxlen=reversal_length)
        self._reversal_lows: deque[float] = deque(maxlen=reversal_length)
        self._reversal_fast = _RollingSma(int(config.reversal_k_smoothing))
        self._reversal_slow = _RollingSma(int(config.reversal_d_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_values: deque[float] = deque(maxlen=stoch_length)
        self._rsi_highs: deque[float] = deque(maxlen=stoch_length)
        self._rsi_lows: deque[float] = deque(maxlen=stoch_length)
        self._stoch_k = _RollingSma(int(config.stoch_k_smoothing))
        self._stoch_d = _RollingSma(int(config.stoch_d_smoothing))
        self._previous_closes: deque[float] = deque(maxlen=2)
        self._reversal_position = 0
        self._stoch_rsi_position = 0
        self._config = config

    def advance(self, high: float, low: float, close: float) -> int:
        self._reversal_values.append(close)
        self._reversal_highs.append(high)
        self._reversal_lows.append(low)
        if len(self._reversal_values) == int(self._config.reversal_length):
            raw = _stochastic(
                self._reversal_values,
                self._reversal_highs,
                self._reversal_lows,
            )
            fast = self._reversal_fast.update(raw)
            slow = self._reversal_slow.update(fast) if fast is not None else None
            if fast is not None and slow is not None and len(self._previous_closes) == 2:
                older, previous = self._previous_closes
                if (
                    older < previous
                    and close > previous
                    and fast < slow
                    and fast > float(self._config.reversal_level)
                ):
                    self._reversal_position = 1
                elif (
                    older > previous
                    and close < previous
                    and fast > slow
                    and fast < float(self._config.reversal_level)
                ):
                    self._reversal_position = -1

        rsi = self._rsi.update(close)
        if rsi is not None:
            self._rsi_values.append(rsi)
            self._rsi_highs.append(rsi)
            self._rsi_lows.append(rsi)
            if len(self._rsi_values) == int(self._config.stoch_length):
                raw_rsi = _stochastic(self._rsi_values, self._rsi_highs, self._rsi_lows)
                k_value = self._stoch_k.update(raw_rsi)
                if k_value is not None:
                    self._stoch_d.update(k_value)
                    if k_value > float(self._config.top_band):
                        self._stoch_rsi_position = 1
                    elif k_value < float(self._config.low_band):
                        self._stoch_rsi_position = -1

        self._previous_closes.append(close)
        return _combine_signal(
            self._reversal_position,
            self._stoch_rsi_position,
            self._config.reverse,
        )


class DualConfirmationReversal(Strategy):
    """Combine persistent 123 reversal and stochastic RSI states.

    The FMZ source uses one-hour bars, enters only when both component states
    agree, closes on disagreement, and optionally reverses the final direction.
    It defines no stop-loss or take-profit behavior.

    Strategy Refactor V3 (2026-09-25): openings are sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``order_quantity``). A reversal closes the open position reduce-only first and opens
    the new side only in ``on_position_closed`` once flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualConfirmationReversalConfig) -> None:
        super().__init__(config)
        if config.low_band >= config.top_band:
            raise ValueError("low_band must be less than top_band")
        if config.top_band > 100.0:
            raise ValueError("top_band must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(config)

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._open(OrderSide.BUY if signal == 1 else OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> int:
        return self._signals.advance(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry deferred."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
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
        self._exit_pending = False
        self._deferred_entry = None
        self._signals = _SignalEngine(self.config)
