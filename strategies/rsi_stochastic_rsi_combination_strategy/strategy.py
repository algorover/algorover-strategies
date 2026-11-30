from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-stochastic-rsi-combination-strategy"


@dataclass(frozen=True)
class _SignalValues:
    """Return the fully warmed indicator values for one close."""

    rsi: float
    stochastic_k: float
    stochastic_d: float


def _signal_side(
    values: _SignalValues,
    *,
    rsi_oversold: float,
    rsi_overbought: float,
    stochastic_oversold: float,
    stochastic_overbought: float,
) -> OrderSide | None:
    """Map the original Pine conditions to a direction without extra filters."""

    if (
        values.stochastic_d < stochastic_oversold
        and values.stochastic_k < stochastic_oversold
        and values.rsi < rsi_oversold
    ):
        return OrderSide.BUY
    if (
        values.stochastic_d > stochastic_overbought
        and values.stochastic_k > stochastic_overbought
        and values.rsi > rsi_overbought
    ):
        return OrderSide.SELL
    return None


class _IndicatorState:
    """Calculate Pine-compatible RSI and smoothed Stochastic RSI values."""

    def __init__(
        self,
        rsi_length: int,
        stochastic_rsi_length: int,
        stochastic_length: int,
        smooth_k: int,
        smooth_d: int,
    ) -> None:
        self._rsi = RelativeStrengthIndex(rsi_length, ma_type=MovingAverageType.WILDER)
        self._stochastic_rsi = RelativeStrengthIndex(
            stochastic_rsi_length,
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_window: deque[float] = deque(maxlen=stochastic_length)
        self._raw_stochastic_window: deque[float | None] = deque(maxlen=smooth_k)
        self._k_window: deque[float | None] = deque(maxlen=smooth_d)

    def update(self, close: float) -> _SignalValues | None:
        self._rsi.update_raw(close)
        self._stochastic_rsi.update_raw(close)
        if not self._rsi.initialized or not self._stochastic_rsi.initialized:
            return None

        stochastic_rsi = float(self._stochastic_rsi.value)
        self._rsi_window.append(stochastic_rsi)
        if len(self._rsi_window) < self._rsi_window.maxlen:
            return None

        lowest = min(self._rsi_window)
        highest = max(self._rsi_window)
        raw_stochastic = (
            None
            if highest == lowest
            else 100.0 * (stochastic_rsi - lowest) / (highest - lowest)
        )
        self._raw_stochastic_window.append(raw_stochastic)
        stochastic_k = self._complete_average(self._raw_stochastic_window)
        self._k_window.append(stochastic_k)
        stochastic_d = self._complete_average(self._k_window)
        if stochastic_k is None or stochastic_d is None:
            return None
        return _SignalValues(
            rsi=float(self._rsi.value),
            stochastic_k=stochastic_k,
            stochastic_d=stochastic_d,
        )

    @staticmethod
    def _complete_average(values: deque[float | None]) -> float | None:
        if len(values) < values.maxlen or any(value is None for value in values):
            return None
        return sum(value for value in values if value is not None) / len(values)

    def reset(self) -> None:
        self._rsi.reset()
        self._stochastic_rsi.reset()
        self._rsi_window.clear()
        self._raw_stochastic_window.clear()
        self._k_window.clear()


class RsiStochasticRsiCombinationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 10
    rsi_oversold: PositiveFloat = 20.0
    rsi_overbought: PositiveFloat = 60.0
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    stochastic_rsi_length: PositiveInt = 14
    stochastic_length: PositiveInt = 14
    stochastic_oversold: PositiveFloat = 20.0
    stochastic_overbought: PositiveFloat = 80.0
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061303
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0012


class RsiStochasticRsiCombination(Strategy):
    """Trade both directions when RSI and Stochastic RSI agree.

    This ports FMZ strategy 434561. The source uses one-minute bars, Wilder RSI,
    and close-priced stop entries. A market order on the completed signal bar is
    the bar-engine representation of that immediately marketable stop order.
    An opposite signal closes the current side and opens the requested side.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source fixed
    one-HYPE ``trade_size`` maps to ``order_fraction`` at the benchmark-window median
    HYPEUSDT close). A reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending. RSI signal thresholds are unchanged (see manifest
    limitations).
    """

    def __init__(self, config: RsiStochasticRsiCombinationConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.stochastic_oversold >= config.stochastic_overbought:
            raise ValueError("stochastic_oversold must be below stochastic_overbought")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._indicators = _IndicatorState(
            rsi_length=int(config.rsi_length),
            stochastic_rsi_length=int(config.stochastic_rsi_length),
            stochastic_length=int(config.stochastic_length),
            smooth_k=int(config.smooth_k),
            smooth_d=int(config.smooth_d),
        )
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
            self._indicators.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        values = self._indicators.update(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if values is None:
            return
        side = _signal_side(
            values,
            rsi_oversold=float(self.config.rsi_oversold),
            rsi_overbought=float(self.config.rsi_overbought),
            stochastic_oversold=float(self.config.stochastic_oversold),
            stochastic_overbought=float(self.config.stochastic_overbought),
        )
        if side is None:
            self.cancel_all_orders(self.config.instrument_id)
            return
        if self._has_pending() or self._already_on_side(side):
            return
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

    def _already_on_side(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_long(self.config.instrument_id)
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._indicators.reset()
        self._exit_pending = False
        self._deferred_entry = None
