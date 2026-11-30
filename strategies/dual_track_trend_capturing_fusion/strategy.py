from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-track-trend-capturing-fusion"


class DualTrackTrendCapturingFusionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    reversal_level: PositiveFloat = 50.0
    fast_period: PositiveInt = 4
    slow_period: PositiveInt = 8
    smoothing_length: PositiveInt = 3
    top_band: float = 0.5
    low_band: float = -0.5
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class _PineEma:
    """Incremental EMA with an SMA seed matching the source bar calculation."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


def next_reversal_position(
    closes: tuple[float, ...],
    fast_k: float | None,
    slow_d: float | None,
    level: float,
    previous: int,
) -> int:
    """Return the persistent 123 Reversal state for the current bar."""
    if len(closes) < 3 or fast_k is None or slow_d is None:
        return previous
    older, prior, current = closes[-3:]
    if older < prior and current > prior and fast_k < slow_d and fast_k > level:
        return 1
    if older > prior and current < prior and fast_k > slow_d and fast_k < level:
        return -1
    return previous


def next_ergodic_position(
    smoothed_smi: float | None,
    low_band: float,
    top_band: float,
    previous: int,
) -> int:
    """Return the persistent SMI Ergodic state for the current bar."""
    if smoothed_smi is None:
        return previous
    if smoothed_smi < low_band:
        return -1
    if smoothed_smi > top_band:
        return 1
    return previous


def combined_position(reversal: int, ergodic: int, reverse: bool = False) -> int:
    """Combine both persistent tracks and optionally apply the source reversal switch."""
    position = reversal if reversal == ergodic and reversal in (-1, 1) else 0
    return -position if reverse else position


class DualTrackTrendCapturingFusion(Strategy):
    """Daily 123 Reversal and SMI Ergodic dual-confirmation strategy.

    FMZ strategy 431235 combines two persistent signal tracks. It holds exposure only
    while both tracks agree, closes when they disagree, and reverses when they agree in
    the opposite direction. The source defines no stop-loss or take-profit behavior.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite agreement closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualTrackTrendCapturingFusionConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.low_band >= config.top_band:
            raise ValueError("low_band must be less than top_band")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.reversal_length),
            int(config.d_length),
            int(config.k_smoothing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._closes: deque[float] = deque(maxlen=3)
        self._price_fast = _PineEma(int(config.fast_period))
        self._price_slow = _PineEma(int(config.slow_period))
        self._absolute_fast = _PineEma(int(config.fast_period))
        self._absolute_slow = _PineEma(int(config.slow_period))
        self._smi_smoothing = _PineEma(int(config.smoothing_length))
        self._previous_close: float | None = None
        self._reversal_position = 0
        self._ergodic_position = 0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if signal == 0:
            if in_position:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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
        # Scaled by 100 so exact boundary prices are not missed by float division.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> int:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._stoch.update_raw(high, low, close)

        fast_k = float(self._stoch.value_k) if self._stoch.initialized else None
        slow_d = float(self._stoch.value_d) if self._stoch.initialized else None
        self._reversal_position = next_reversal_position(
            tuple(self._closes),
            fast_k,
            slow_d,
            float(self.config.reversal_level),
            self._reversal_position,
        )

        smoothed_smi = self._update_smi(close)
        self._ergodic_position = next_ergodic_position(
            smoothed_smi,
            float(self.config.low_band),
            float(self.config.top_band),
            self._ergodic_position,
        )
        return combined_position(
            self._reversal_position,
            self._ergodic_position,
            self.config.reverse,
        )

    def _update_smi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close

        numerator_fast = self._price_fast.update(change)
        denominator_fast = self._absolute_fast.update(abs(change))
        numerator = self._price_slow.update(numerator_fast) if numerator_fast is not None else None
        denominator = (
            self._absolute_slow.update(denominator_fast)
            if denominator_fast is not None
            else None
        )
        if numerator is None or denominator is None or denominator == 0.0:
            return None
        return self._smi_smoothing.update(numerator / denominator)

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
        self._stoch.reset()
        self._closes.clear()
        self._price_fast.reset()
        self._price_slow.reset()
        self._absolute_fast.reset()
        self._absolute_slow.reset()
        self._smi_smoothing.reset()
        self._previous_close = None
        self._reversal_position = 0
        self._ergodic_position = 0
        self._exit_pending = False
        self._deferred_entry = None
