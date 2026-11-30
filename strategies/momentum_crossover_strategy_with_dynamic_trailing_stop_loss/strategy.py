from __future__ import annotations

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


class _PineEma:
    """Maintain an EMA seeded from the first available close, as in Pine."""

    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _WilderRma:
    """Maintain Pine's Wilder moving average with an initial SMA seed."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._pending: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._pending.append(value)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
        else:
            self.value = (
                (self._length - 1) * self.value + value
            ) / self._length
        return self.value

    def reset(self) -> None:
        self._pending.clear()
        self.value = None


class _FmzDmi:
    """Calculate the executable FMZ DMI formula from completed bars.

    Unlike standard DMI, the FMZ source divides smoothed directional movement
    by the current true range rather than a smoothed true range. The returned
    tuple contains ADX, positive DI, and negative DI in that order.
    """

    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._plus_rma = _WilderRma(di_length)
        self._minus_rma = _WilderRma(di_length)
        self._adx_rma = _WilderRma(adx_smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._last_plus = 0.0
        self._last_minus = 0.0
        self.adx = 0.0
        self.plus = 0.0
        self.minus = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_high is None:
            self._previous_high = high
            self._previous_low = low
            self._previous_close = close
            return

        assert self._previous_low is not None
        assert self._previous_close is not None
        upward_move = high - self._previous_high
        downward_move = self._previous_low - low
        plus_dm = upward_move if upward_move > downward_move and upward_move > 0.0 else 0.0
        minus_dm = downward_move if downward_move > upward_move and downward_move > 0.0 else 0.0
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        smoothed_plus = self._plus_rma.update(plus_dm)
        smoothed_minus = self._minus_rma.update(minus_dm)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        if smoothed_plus is None or smoothed_minus is None:
            return

        if true_range != 0.0:
            self._last_plus = 100.0 * smoothed_plus / true_range
            self._last_minus = 100.0 * smoothed_minus / true_range
        self.plus = self._last_plus
        self.minus = self._last_minus
        denominator = self.plus + self.minus
        dx = 0.0 if denominator == 0.0 else 100.0 * abs(self.plus - self.minus) / denominator
        adx = self._adx_rma.update(dx)
        if adx is not None:
            self.adx = adx
            self.initialized = True

    def reset(self) -> None:
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._adx_rma.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._last_plus = 0.0
        self._last_minus = 0.0
        self.adx = 0.0
        self.plus = 0.0
        self.minus = 0.0
        self.initialized = False


def _ema_cross_direction(
    previous_short: float | None,
    previous_long: float | None,
    current_short: float,
    current_long: float,
) -> int:
    """Return 1 for a bullish cross, -1 for a bearish cross, or otherwise 0."""
    if previous_short is None or previous_long is None:
        return 0
    if current_short > current_long and previous_short <= previous_long:
        return 1
    if current_short < current_long and previous_short >= previous_long:
        return -1
    return 0


def _dmi_allows(direction: int, adx: float, plus: float, minus: float) -> bool:
    """Preserve the source's numeric-to-boolean DMI expressions."""
    if direction > 0:
        return plus > minus or (bool(plus) and adx > minus)
    if direction < 0:
        return minus > plus or (bool(minus) and adx > plus)
    return False


STRATEGY_SLUG = "momentum-crossover-strategy-with-dynamic-trailing-stop-loss"


class MomentumCrossoverDynamicTrailingStopLossStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 9
    long_ema_period: PositiveInt = 21
    risk_percentage_ema: PositiveFloat = 1.0
    adx_smoothing: PositiveInt = 17
    di_length: PositiveInt = 17
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.022322


class MomentumCrossoverDynamicTrailingStopLossStrategy(Strategy):
    """Trade dual-confirmed EMA crossover signals on completed daily bars.

    The FMZ title and prose mention a trailing stop, but the executable source
    contains no stop or take-profit orders. Its risk percentage input is also
    unused. This port preserves the executable signal behavior.

    Strategy Refactor V3: the source fixed one-unit quantity is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (``order_fraction`` maps one ETH at the benchmark-window median daily close).
    A reversal closes reduce-only first and opens the opposite side only once
    ``on_position_closed`` proves the account flat with nothing pending (same bar
    only). An added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending. A net position without a strategy position record
    (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(
        self,
        config: MomentumCrossoverDynamicTrailingStopLossStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.short_ema_period >= config.long_ema_period:
            raise ValueError("short_ema_period must be less than long_ema_period")
        if config.risk_percentage_ema < 0.1 or config.risk_percentage_ema > 5.0:
            raise ValueError("risk_percentage_ema must be between 0.1 and 5.0")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = _PineEma(int(config.short_ema_period))
        self._long_ema = _PineEma(int(config.long_ema_period))
        self._dmi = _FmzDmi(int(config.di_length), int(config.adx_smoothing))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._advance_indicators(bar)
        if not self._dmi.initialized:
            direction = 0
        allowed = direction != 0 and _dmi_allows(
            direction, self._dmi.adx, self._dmi.plus, self._dmi.minus,
        )
        self._trade(bar, direction, allowed)

    def _trade(self, bar: Bar, direction: int, allowed: bool) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction == 0 or self._has_pending_orders():
            return

        close = bar.close.as_double()
        if direction > 0:
            if is_short:
                if allowed:
                    self._reverse(OrderSide.BUY, close)
                else:
                    self.close_all_positions(instrument_id, reduce_only=True)
            elif allowed and not is_long:
                self._enter(OrderSide.BUY, close)
        else:
            if is_long:
                if allowed:
                    self._reverse(OrderSide.SELL, close)
                else:
                    self.close_all_positions(instrument_id, reduce_only=True)
            elif allowed and not is_short:
                self._enter(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the current net position; the opposite entry waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending_orders() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Missing strategy position record (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance_indicators(self, bar: Bar) -> int:
        previous_short = self._short_ema.value
        previous_long = self._long_ema.value
        close = bar.close.as_double()
        current_short = self._short_ema.update(close)
        current_long = self._long_ema.update(close)
        self._dmi.update(bar.high.as_double(), bar.low.as_double(), close)
        return _ema_cross_direction(
            previous_short,
            previous_long,
            current_short,
            current_long,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._short_ema.reset()
        self._long_ema.reset()
        self._dmi.reset()
        self._exit_pending = False
        self._deferred_entry = None
