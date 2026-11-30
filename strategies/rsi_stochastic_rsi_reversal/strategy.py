from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-stochastic-rsi-reversal"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


def _crossed_above(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return Pine-compatible crossover state for two finite series."""
    return previous_left <= previous_right and left > right


def _crossed_below(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return Pine-compatible crossunder state for two finite series."""
    return previous_left >= previous_right and left < right


def _signal_flags(
    previous_k: float,
    previous_d: float,
    rsi: float,
    k: float,
    d: float,
    rsi_overbought: float,
    rsi_oversold: float,
    stoch_overbought: float,
    stoch_oversold: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, long exit, short entry, and short exit flags."""
    crossover = _crossed_above(previous_k, previous_d, k, d)
    crossunder = _crossed_below(previous_k, previous_d, k, d)
    long_entry = rsi < rsi_oversold and k < stoch_oversold and crossover
    long_exit = rsi > rsi_overbought or crossunder
    short_entry = rsi > rsi_overbought and k > stoch_overbought and crossunder
    short_exit = rsi < rsi_oversold or crossover
    return long_entry, long_exit, short_entry, short_exit


class _StochasticRsi:
    """Calculate Pine-style Stochastic RSI with simple K and D smoothing."""

    def __init__(self, length: int, smooth_k: int, smooth_d: int) -> None:
        self._length = length
        self._smooth_k = smooth_k
        self._smooth_d = smooth_d
        self._rsi_values: deque[float] = deque(maxlen=length)
        self._raw_values: deque[float] = deque(maxlen=smooth_k)
        self._k_values: deque[float] = deque(maxlen=smooth_d)

    def update(self, rsi: float) -> tuple[float, float] | None:
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self._length:
            return None
        low = min(self._rsi_values)
        high = max(self._rsi_values)
        if high != low:
            raw = 100.0 * (rsi - low) / (high - low)
            self._raw_values.append(raw)
        if len(self._raw_values) < self._smooth_k:
            return None
        k = sum(self._raw_values) / self._smooth_k
        self._k_values.append(k)
        if len(self._k_values) < self._smooth_d:
            return None
        d = sum(self._k_values) / self._smooth_d
        return k, d

    def reset(self) -> None:
        self._rsi_values.clear()
        self._raw_values.clear()
        self._k_values.clear()


class RsiStochasticRsiReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    stoch_overbought: PositiveFloat = 80.0
    stoch_oversold: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class RsiStochasticRsiReversal(Strategy):
    """Trade one-hour reversals confirmed by RSI and Stochastic RSI.

    Entries and exits use completed bar closes. Opposite entry signals reverse
    an existing position, matching Pine strategy.entry behavior with pyramiding
    disabled. No stop-loss or take-profit exists in the source strategy.

    The Nautilus RSI value is on a 0-1 scale while the thresholds are 0-100 levels; the
    comparison is kept unchanged from the accepted port (owner decision), so at preset
    levels the RSI oversold test always passes and the short entry never fires.

    Changelog 2026-09-26: Strategy Refactor V3. The former ``notional_fraction`` of
    account balance is a managed ``order_fraction`` of ``initial_capital x leverage``
    sized through the shared capital-fraction decision with the Runtime exposure
    snapshot. A reversal first closes the open position reduce-only and opens the new
    side only from ``on_position_closed`` once flat with nothing pending (the former
    single combined reversing order is gone). Added ``stop_loss_pct`` loss exit from the
    actual average fill on completed bars; it (or a position without an average entry,
    e.g. after a restart) cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiStochasticRsiReversalConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.stoch_oversold >= config.stoch_overbought:
            raise ValueError("stoch_oversold must be less than stoch_overbought")
        if config.rsi_overbought > 100 or config.stoch_overbought > 100:
            raise ValueError("oscillator levels must not exceed 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._stoch_rsi = _StochasticRsi(
            int(config.stoch_length),
            int(config.smooth_k),
            int(config.smooth_d),
        )
        self._previous_kd: tuple[float, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        previous = self._previous_kd
        current = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._current_side()
        if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
            if self._latch_exit(side != 0):
                return
        if current is None or previous is None or self._has_pending():
            return
        rsi, k, d = current
        if not all(isfinite(value) for value in (rsi, k, d, *previous)):
            return
        long_entry, long_exit, short_entry, short_exit = _signal_flags(
            previous[0],
            previous[1],
            rsi,
            k,
            d,
            float(self.config.rsi_overbought),
            float(self.config.rsi_oversold),
            float(self.config.stoch_overbought),
            float(self.config.stoch_oversold),
        )
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        close = bar.close.as_double()
        if long_entry and not is_long:
            self._submit_target(1, close)
        elif short_entry and not is_short:
            self._submit_target(-1, close)
        elif (is_long and long_exit) or (is_short and short_exit):
            self._close_position()

    def _advance(self, bar: Bar) -> tuple[float, float, float] | None:
        self._rsi.update_raw(bar.close.as_double())
        if not self._rsi.initialized:
            return None
        values = self._stoch_rsi.update(float(self._rsi.value))
        if values is None:
            self._previous_kd = None
            return None
        k, d = values
        previous = self._previous_kd
        self._previous_kd = (k, d)
        if previous is None:
            return None
        return float(self._rsi.value), k, d

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target(self, target: int, price: float) -> None:
        """Move to a net target without pyramiding.

        An opposite position is closed reduce-only first; the new side opens only from
        ``on_position_closed`` once actually flat with no pending orders.
        """
        current_side = self._current_side()
        if target == current_side:
            return
        if current_side != 0:
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._deferred_entry is not None or self._has_pending():
            return
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._open(target, price)

    def _open(self, target: int, price: float) -> None:
        quantity = self._target_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _target_quantity(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._stoch_rsi.reset()
        self._previous_kd = None
        self._exit_pending = False
        self._deferred_entry = None
