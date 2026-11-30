from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _CrossValues:
    """Hold the previous and current smoothed oscillator values."""

    previous_k: float
    previous_d: float
    current_k: float
    current_d: float


def _signal_side(
    values: _CrossValues,
    *,
    overbought: float,
    oversold: float,
) -> OrderSide | None:
    """Return the Pine-compatible direction for a completed bar."""

    crossed_above = (
        values.current_k > values.current_d
        and values.previous_k <= values.previous_d
    )
    crossed_below = (
        values.current_k < values.current_d
        and values.previous_k >= values.previous_d
    )
    if values.current_k < oversold and crossed_above:
        return OrderSide.BUY
    if values.current_k > overbought and crossed_below:
        return OrderSide.SELL
    return None


class _IndicatorState:
    """Calculate Wilder RSI and the source's two SMA smoothing stages."""

    def __init__(
        self,
        rsi_length: int,
        stoch_length: int,
        k_period: int,
        d_period: int,
    ) -> None:
        self._rsi = RelativeStrengthIndex(
            rsi_length,
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_window: deque[float] = deque(maxlen=stoch_length)
        self._stoch_window: deque[float | None] = deque(maxlen=k_period)
        self._k_window: deque[float | None] = deque(maxlen=d_period)
        self._previous: tuple[float, float] | None = None

    def update(self, close: float) -> _CrossValues | None:
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None

        rsi = float(self._rsi.value)
        self._rsi_window.append(rsi)
        if len(self._rsi_window) < self._rsi_window.maxlen:
            return None

        lowest = min(self._rsi_window)
        highest = max(self._rsi_window)
        raw_stoch = None if highest == lowest else 100.0 * (rsi - lowest) / (highest - lowest)
        self._stoch_window.append(raw_stoch)
        current_k = self._complete_average(self._stoch_window)
        self._k_window.append(current_k)
        current_d = self._complete_average(self._k_window)
        if current_k is None or current_d is None:
            return None

        previous = self._previous
        self._previous = (current_k, current_d)
        if previous is None:
            return None
        return _CrossValues(previous[0], previous[1], current_k, current_d)

    @staticmethod
    def _complete_average(values: deque[float | None]) -> float | None:
        """Return an SMA only when every value in its fixed window exists."""

        if len(values) < values.maxlen or any(value is None for value in values):
            return None
        return sum(value for value in values if value is not None) / len(values)

    def reset(self) -> None:
        self._rsi.reset()
        self._rsi_window.clear()
        self._stoch_window.clear()
        self._k_window.clear()
        self._previous = None


STRATEGY_SLUG = "stoch-rsi-reversal"


class StochRsiReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    k_period: PositiveInt = 3
    d_period: PositiveInt = 3
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class StochRsiReversal(Strategy):
    """Reverse between long and short on extreme Stochastic RSI crosses.

    This ports FMZ strategy 442838 on completed daily bars. A bullish cross
    below the oversold level opens long and closes short. A bearish cross above
    the overbought level closes long and opens short. The source defines no
    independent stop loss or take profit.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate replaces the
    fixed 1-unit trade_size; added percent stop (not in the source) from the actual average
    entry with an exit latch; reversals close reduce-only first and open only once flat with
    nothing pending.
    """

    def __init__(self, config: StochRsiReversalConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be below overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._indicators = _IndicatorState(
            rsi_length=int(config.rsi_length),
            stoch_length=int(config.stoch_length),
            k_period=int(config.k_period),
            d_period=int(config.d_period),
        )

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        side = self._signal(bar)
        if self._risk_exit(bar):
            return
        if side is None or self._has_pending():
            return
        # Close any opposite position reduce-only first; the new side opens only once flat.
        self._reverse_to(side, bar.close.as_double())

    def _signal(self, bar: Bar) -> OrderSide | None:
        values = self._indicators.update(bar.close.as_double())
        if values is None:
            return None
        return _signal_side(
            values,
            overbought=float(self.config.overbought),
            oversold=float(self.config.oversold),
        )

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse_to(self, side: OrderSide, price: float, *, closing: bool = False) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not closing and (
            (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        ):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._indicators.reset()
