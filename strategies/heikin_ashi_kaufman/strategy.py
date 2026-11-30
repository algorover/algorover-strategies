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


STRATEGY_SLUG = "heikin-ashi-kaufman"


def kaufman_step(
    *,
    price: float,
    previous_kama: float,
    prices: tuple[float, ...],
    length: int,
    fast_end: float,
    slow_end: float,
) -> float:
    """Return the next Pine-compatible recursive KAMA value.

    ``prices`` contains the current price and available prior prices in
    chronological order. Missing history produces a zero efficiency ratio,
    matching the source series behavior before ``length`` bars are available.
    """
    if len(prices) <= length:
        efficiency_ratio = 0.0
    else:
        signal = abs(price - prices[-1 - length])
        noise = sum(abs(prices[index] - prices[index - 1]) for index in range(1, len(prices)))
        efficiency_ratio = signal / noise if noise != 0.0 else 0.0

    fast_constant = 2.0 / (fast_end + 1.0)
    slow_constant = 2.0 / (slow_end + 1.0)
    smoothing = (
        efficiency_ratio * (fast_constant - slow_constant) + slow_constant
    ) ** 2
    return previous_kama + smoothing * (price - previous_kama)


def ema_step(value: float, previous: float | None, period: int) -> float:
    """Return one standard exponential moving-average update."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return previous + alpha * (value - previous)


def crossover_signal(
    *,
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
) -> str | None:
    """Return the source entry direction for a completed crossover bar."""
    if previous_fast is None or previous_slow is None:
        return None
    if fast > slow and previous_fast <= previous_slow:
        return "LONG"
    if fast < slow and previous_fast >= previous_slow:
        return "SHORT"
    return None


class HeikinAshiKaufmanConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the executable HLC3/Kaufman source path."""

    instrument_id: InstrumentId
    bar_type: BarType
    hlc3_shift: PositiveInt = 1
    slow_ema_period: PositiveInt = 20
    kama_length: PositiveInt = 5
    fast_end: PositiveFloat = 2.5
    slow_end: PositiveFloat = 20.0
    warmup_days: PositiveInt = 25
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class HeikinAshiKaufman(Strategy):
    """Trade crossings of shifted daily HLC3 and an EMA-smoothed KAMA.

    The FMZ source leaves its Heikin-Ashi requests commented out and executes
    against regular ticker HLC3. Opposite entries reverse the current net
    position; the source has no independent stop-loss or take-profit.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (sized at the bar HLC3 as before). A reversal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed`` proves
    the account flat with no pending orders, instead of one order for target plus current
    quantity. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HeikinAshiKaufmanConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self._prices: deque[float] = deque(maxlen=config.kama_length + 1)
        self._hlc3_values: deque[float] = deque(maxlen=config.hlc3_shift + 1)
        self._kama = 0.0
        self._slow_ema: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        if self.config.fast_end >= self.config.slow_end:
            raise ValueError("fast_end must be less than slow_end")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required_days = max(
            self.config.kama_length + 1,
            self.config.hlc3_shift + self.config.slow_ema_period,
        )
        if timedelta(days=self.config.warmup_days) < self.config.bar_type.spec.timedelta * required_days:
            raise ValueError("warmup_days does not cover the indicator history")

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._process_bar(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return
        side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        price = (bar.high.as_double() + bar.low.as_double() + bar.close.as_double()) / 3.0
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def _process_bar(self, bar: Bar, *, trade: bool) -> str | None:
        """Update indicators; return the crossover direction when trading."""
        hlc3 = (
            bar.high.as_double() + bar.low.as_double() + bar.close.as_double()
        ) / 3.0
        self._prices.append(hlc3)
        self._hlc3_values.append(hlc3)
        self._kama = kaufman_step(
            price=hlc3,
            previous_kama=self._kama,
            prices=tuple(self._prices),
            length=self.config.kama_length,
            fast_end=float(self.config.fast_end),
            slow_end=float(self.config.slow_end),
        )
        self._slow_ema = ema_step(
            self._kama,
            self._slow_ema,
            self.config.slow_ema_period,
        )
        if len(self._hlc3_values) <= self.config.hlc3_shift:
            return None

        fast = self._hlc3_values[-1 - self.config.hlc3_shift]
        slow = self._slow_ema
        signal = crossover_signal(
            previous_fast=self._previous_fast,
            previous_slow=self._previous_slow,
            fast=fast,
            slow=slow,
        )
        self._previous_fast = fast
        self._previous_slow = slow
        return signal if trade else None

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._prices.clear()
        self._hlc3_values.clear()
        self._kama = 0.0
        self._slow_ema = None
        self._previous_fast = None
        self._previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
