from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-momentum-oscillator-trailing-stop-strategy"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


class DynamicMomentumOscillatorTrailingStopStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    stoch_k_length: PositiveInt = 14
    stoch_d_length: PositiveInt = 3
    stoch_smooth: PositiveInt = 3
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.02233


class DynamicMomentumOscillatorTrailingStopStrategy(Strategy):
    """Bollinger and stochastic reversal entries with an ATR trailing stop.

    FMZ strategy 442115 enters long below the lower Bollinger Band when the
    smoothed stochastic K is below 20, and enters short above the upper band
    when K is above 80. Opposite signals reverse the position. The trailing
    stop activates after a favorable move of 1.5 ATR and then follows the best
    favorable bar extreme without moving away from price.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. Reversals already close first and open on a later bar
    only when flat with no pending orders. The trailing stop only arms after a favorable
    move, so the added ``stop_loss_pct`` loss exit (not in the source) is checked on
    completed bars from the actual average fill and latches a reduce-only exit until flat.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    ``quantity``; stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicMomentumOscillatorTrailingStopStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        # The source declares D length but only consumes smoothed K. Keeping it
        # in this verified constructor preserves the source input and warm-up.
        self._stoch = Stochastics(
            int(config.stoch_k_length),
            int(config.stoch_d_length),
            int(config.stoch_smooth),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._atr = AverageTrueRange(int(config.atr_length))
        self._entry_reference: float | None = None
        self._trail_active = False
        self._trail_extreme: float | None = None
        self._trail_stop: float | None = None
        self._queued_reversal: OrderSide | None = None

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
        long_signal, short_signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if is_long or is_short:
            if self._update_trailing_stop(bar, is_long=is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trailing_state()
                return
            if (is_long and short_signal) or (is_short and long_signal):
                self._queued_reversal = OrderSide.SELL if is_long else OrderSide.BUY
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trailing_state()
            return

        if self._queued_reversal is not None:
            side = self._queued_reversal
            self._queued_reversal = None
            self._enter(side, bar.close.as_double())
        elif long_signal:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_signal:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return the current ``(long, short)`` signals."""

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._stoch.update_raw(high, low, close)
        self._atr.update_raw(high, low, close)
        if len(self._closes) < int(self.config.bb_length) or not self._stoch.initialized:
            return False, False
        lower, upper = self._bollinger_bounds(
            tuple(self._closes),
            float(self.config.bb_std_dev),
        )
        return self._signals(close, lower, upper, float(self._stoch.value_k))

    @staticmethod
    def _bollinger_bounds(closes: tuple[float, ...], multiplier: float) -> tuple[float, float]:
        """Return ``(lower, upper)`` using Pine's population standard deviation."""

        mean = sum(closes) / len(closes)
        variance = sum((value - mean) ** 2 for value in closes) / len(closes)
        deviation = sqrt(variance) * multiplier
        return mean - deviation, mean + deviation

    @staticmethod
    def _signals(close: float, lower: float, upper: float, stoch_k: float) -> tuple[bool, bool]:
        """Return the source's strict long and short entry conditions."""

        return close < lower and stoch_k < 20.0, close > upper and stoch_k > 80.0

    def _update_trailing_stop(self, bar: Bar, *, is_long: bool) -> bool:
        if self._entry_reference is None or not self._atr.initialized:
            return False
        distance = float(self._atr.value) * float(self.config.atr_multiplier)
        active, extreme, stop, triggered = self._next_trailing_stop(
            is_long=is_long,
            entry=self._entry_reference,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            distance=distance,
            active=self._trail_active,
            previous_extreme=self._trail_extreme,
            previous_stop=self._trail_stop,
        )
        self._trail_active = active
        self._trail_extreme = extreme
        self._trail_stop = stop
        return triggered

    @staticmethod
    def _next_trailing_stop(
        *,
        is_long: bool,
        entry: float,
        high: float,
        low: float,
        distance: float,
        active: bool,
        previous_extreme: float | None,
        previous_stop: float | None,
    ) -> tuple[bool, float | None, float | None, bool]:
        """Advance a bar-based trailing stop.

        The return structure is ``(active, favorable_extreme, stop, triggered)``.
        Once activated, a widening ATR cannot move the stop away from price.
        """

        if distance <= 0.0:
            return active, previous_extreme, previous_stop, False
        if is_long:
            if not active and high < entry + distance:
                return False, previous_extreme, previous_stop, False
            extreme = max(high, previous_extreme if previous_extreme is not None else high)
            candidate = extreme - distance
            stop = max(candidate, previous_stop) if previous_stop is not None else candidate
            return True, extreme, stop, low <= stop
        if not active and low > entry - distance:
            return False, previous_extreme, previous_stop, False
        extreme = min(low, previous_extreme if previous_extreme is not None else low)
        candidate = extreme + distance
        stop = min(candidate, previous_stop) if previous_stop is not None else candidate
        return True, extreme, stop, high >= stop

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
        """
        self._exit_pending = True
        self._queued_reversal = None
        self._clear_trailing_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        self._entry_reference = reference_price
        self._trail_active = False
        self._trail_extreme = None
        self._trail_stop = None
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

    def _clear_trailing_state(self) -> None:
        self._entry_reference = None
        self._trail_active = False
        self._trail_extreme = None
        self._trail_stop = None

    def on_stop(self) -> None:
        self._queued_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._stoch.reset()
        self._atr.reset()
        self._queued_reversal = None
        self._exit_pending = False
        self._clear_trailing_state()
