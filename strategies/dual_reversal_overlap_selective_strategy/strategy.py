from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def stochastic_value(
    source: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return Pine-compatible stochastic output for one complete window."""
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and equal length")
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (source - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    """Return the sticky 123 reversal leg state used by the FMZ source."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def dss_state(
    *,
    dss: float,
    trigger: float,
    overbought: float,
    oversold: float,
    previous: int,
) -> int:
    """Return the sticky DSS leg state without correcting its source direction."""
    if trigger < dss and trigger < oversold:
        return -1
    if trigger > dss and trigger > overbought:
        return 1
    return previous


def combined_signal(reversal: int, dss: int, trade_reverse: bool) -> int:
    """Return 1 or -1 only when both sticky legs agree, otherwise 0."""
    signal = reversal if reversal == dss and reversal in (-1, 1) else 0
    return -signal if trade_reverse else signal


def _ema_next(previous: float | None, value: float, period: int) -> float:
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


STRATEGY_SLUG = "dual-reversal-overlap-selective-strategy"


class DualReversalOverlapSelectiveStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    dss_period: PositiveInt = 10
    dss_ema_length: PositiveInt = 9
    dss_trigger_length: PositiveInt = 5
    dss_overbought: PositiveFloat = 80.0
    dss_oversold: PositiveFloat = 20.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualReversalOverlapSelectiveStrategy(Strategy):
    """Combine the FMZ 123 reversal and double-smoothed stochastic legs.

    FMZ strategy 430268 runs on one-hour bars. Each sub-strategy keeps its last
    non-neutral state, while the position is flat whenever their states differ.
    Orders are placed only when the combined signal changes, as in the source.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A combined-signal reversal closes the position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The source defines no stop-loss; the added ``stop_loss_pct``
    loss exit closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price and latches (cancel open orders, keep closing) until flat
    with nothing pending. Because entries only follow a signal change, the stopped side is
    not re-entered until the combined signal changes.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualReversalOverlapSelectiveStrategyConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        if config.dss_overbought >= 100.0:
            raise ValueError("dss_overbought must be less than 100")
        if config.dss_oversold >= config.dss_overbought:
            raise ValueError("dss_oversold must be less than dss_overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        price_history = max(int(config.stochastic_period), int(config.dss_period), 3)
        self._highs: deque[float] = deque(maxlen=price_history)
        self._lows: deque[float] = deque(maxlen=price_history)
        self._closes: deque[float] = deque(maxlen=price_history)
        self._raw_reversal_stoch: deque[float] = deque(
            maxlen=int(config.stochastic_k_smoothing),
        )
        self._fast_reversal_stoch: deque[float] = deque(
            maxlen=int(config.stochastic_d_period),
        )
        self._dss_precalc_history: deque[float] = deque(maxlen=int(config.dss_period))
        self._dss_precalc_ema: float | None = None
        self._dss_ema: float | None = None
        self._dss_trigger_ema: float | None = None
        self._reversal_position = 0
        self._dss_position = 0
        self._desired = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending and self._latch_exit(in_position):
            # Keep the source indicator state current; no entry while the exit is in progress.
            self._advance(bar, trade=False)
            return
        self._advance(bar, trade=True)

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

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(close)

        reversal_ready = self._advance_reversal(close)
        dss_ready = self._advance_dss(close)
        if not reversal_ready or not dss_ready:
            return None

        signal = combined_signal(
            self._reversal_position,
            self._dss_position,
            self.config.trade_reverse,
        )
        if signal == self._desired:
            return signal
        self._desired = signal
        if trade and not self._has_pending():
            self._rebalance(signal, close)
        return signal

    def _advance_reversal(self, close: float) -> bool:
        period = int(self.config.stochastic_period)
        if len(self._highs) < period or len(self._closes) < 3:
            return False
        raw = stochastic_value(
            close,
            tuple(list(self._highs)[-period:]),
            tuple(list(self._lows)[-period:]),
        )
        if raw is None:
            return False
        self._raw_reversal_stoch.append(raw)
        if len(self._raw_reversal_stoch) < self.config.stochastic_k_smoothing:
            return False
        fast = sum(self._raw_reversal_stoch) / len(self._raw_reversal_stoch)
        self._fast_reversal_stoch.append(fast)
        if len(self._fast_reversal_stoch) < self.config.stochastic_d_period:
            return False
        slow = sum(self._fast_reversal_stoch) / len(self._fast_reversal_stoch)
        self._reversal_position = reversal123_state(
            (self._closes[-3], self._closes[-2], self._closes[-1]),
            fast=fast,
            slow=slow,
            level=float(self.config.stochastic_level),
            previous=self._reversal_position,
        )
        return True

    def _advance_dss(self, close: float) -> bool:
        period = int(self.config.dss_period)
        if len(self._highs) < period:
            return False
        raw = stochastic_value(
            close,
            tuple(list(self._highs)[-period:]),
            tuple(list(self._lows)[-period:]),
        )
        if raw is None:
            return False
        self._dss_precalc_ema = _ema_next(
            self._dss_precalc_ema,
            raw,
            int(self.config.dss_ema_length),
        )
        self._dss_precalc_history.append(self._dss_precalc_ema)
        if len(self._dss_precalc_history) < period:
            return False
        nested = stochastic_value(
            self._dss_precalc_ema,
            tuple(self._dss_precalc_history),
            tuple(self._dss_precalc_history),
        )
        if nested is None:
            return False
        self._dss_ema = _ema_next(
            self._dss_ema,
            nested,
            int(self.config.dss_ema_length),
        )
        self._dss_trigger_ema = _ema_next(
            self._dss_trigger_ema,
            self._dss_ema,
            int(self.config.dss_trigger_length),
        )
        self._dss_position = dss_state(
            dss=self._dss_ema,
            trigger=self._dss_trigger_ema,
            overbought=float(self.config.dss_overbought),
            oversold=float(self.config.dss_oversold),
            previous=self._dss_position,
        )
        return True

    def _rebalance(self, desired: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if desired == 1:
            if is_short:
                self._defer_flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif desired == -1:
            if is_long:
                self._defer_flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_reversal_stoch.clear()
        self._fast_reversal_stoch.clear()
        self._dss_precalc_history.clear()
        self._dss_precalc_ema = None
        self._dss_ema = None
        self._dss_trigger_ema = None
        self._reversal_position = 0
        self._dss_position = 0
        self._desired = 0
        self._exit_pending = False
        self._deferred_entry = None
