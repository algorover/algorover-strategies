from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-sma-stochastic-breakeven"


class DualSmaStochasticBreakevenConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_period: PositiveInt = 34
    slow_sma_period: PositiveInt = 200
    stochastic_k_period: PositiveInt = 9
    stochastic_d_period: PositiveInt = 3
    stochastic_smooth_k: PositiveInt = 3
    long_stochastic_floor: PositiveFloat = 20.0
    short_stochastic_ceiling: PositiveFloat = 80.0
    stop_loss_percent: PositiveFloat = 2.0
    take_profit_percent: PositiveFloat = 4.0
    breakeven_trigger_percent: PositiveFloat = 2.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DualSmaStochasticBreakeven(Strategy):
    """Dual-SMA crossover strategy with a smoothed Stochastic filter.

    Signals are evaluated from completed one-hour bars. Protective exits are
    evaluated from bar extremes, while the breakeven stop is armed only after
    a completed bar closes beyond its trigger. This preserves the source's
    close-driven trigger without applying it retroactively within that bar.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the former balance-based allocation_percent).
    An opposite signal closes reduce-only first and the new entry is submitted on a
    later bar only when flat with no pending orders. A stop or take-profit exit latches
    (cancel open orders, keep closing reduce-only) until flat with nothing pending; a net
    position without a strategy position record is closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DualSmaStochasticBreakevenConfig) -> None:
        super().__init__(config)
        if config.fast_sma_period >= config.slow_sma_period:
            raise ValueError("fast_sma_period must be less than slow_sma_period")
        if config.long_stochastic_floor >= config.short_stochastic_ceiling:
            raise ValueError("long_stochastic_floor must be below short_stochastic_ceiling")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.slow_sma_period + 1)
        self._highs: deque[float] = deque(maxlen=config.stochastic_k_period)
        self._lows: deque[float] = deque(maxlen=config.stochastic_k_period)
        self._raw_stochastic: deque[float] = deque(maxlen=config.stochastic_smooth_k)
        self._stochastic_k_values: deque[float] = deque(maxlen=config.stochastic_d_period)
        self._breakeven_side = 0
        self._pending_entry_direction = 0
        self._exit_pending = False
        self._exit_pending = False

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
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._closes[-1] if self._closes else None
        previous_fast_sma = self._sma(self.config.fast_sma_period)

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        stochastic_k = self._update_stochastic(close)
        fast_sma = self._sma(self.config.fast_sma_period)
        slow_sma = self._sma(self.config.slow_sma_period)

        if not trade:
            return
        position_side, entry_price = self._position_state()
        net_exposed = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (net_exposed and position_side == 0):
            # Latched exit, or a net position without a strategy record: close first.
            if self._latch_exit(net_exposed or position_side != 0):
                return
            position_side, entry_price = 0, None
        if position_side == 0:
            self._breakeven_side = 0
            if self._pending_entry_direction != 0 and not self._has_pending_orders():
                direction = self._pending_entry_direction
                self._pending_entry_direction = 0
                self._submit_entry(direction, close)
                return
        elif entry_price is not None:
            exit_reason, arm_breakeven = self._exit_decision(
                side=position_side,
                entry_price=entry_price,
                high=high,
                low=low,
                close=close,
                breakeven_armed=self._breakeven_side == position_side,
            )
            if exit_reason is not None:
                self._latch_exit(True)
                return
            if arm_breakeven:
                self._breakeven_side = position_side

        if None in (previous_close, previous_fast_sma, fast_sma, slow_sma, stochastic_k):
            return
        direction = self._signal_direction(
            previous_close=float(previous_close),
            previous_fast_sma=float(previous_fast_sma),
            close=close,
            fast_sma=float(fast_sma),
            slow_sma=float(slow_sma),
            stochastic_k=float(stochastic_k),
            long_stochastic_floor=self.config.long_stochastic_floor,
            short_stochastic_ceiling=self.config.short_stochastic_ceiling,
        )
        if direction == 0 or direction == position_side or self._has_pending_orders():
            return
        if position_side != 0:
            self._pending_entry_direction = direction
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(direction, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry_direction = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _sma(self, period: int) -> float | None:
        if len(self._closes) < period:
            return None
        values = list(self._closes)[-period:]
        return sum(values) / period

    def _update_stochastic(self, close: float) -> float | None:
        if len(self._highs) < self.config.stochastic_k_period:
            return None
        lowest = min(self._lows)
        highest = max(self._highs)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_stochastic.append(raw)
        if len(self._raw_stochastic) < self.config.stochastic_smooth_k:
            return None
        smoothed_k = sum(self._raw_stochastic) / self.config.stochastic_smooth_k
        self._stochastic_k_values.append(smoothed_k)
        return smoothed_k

    @staticmethod
    def _signal_direction(
        *,
        previous_close: float,
        previous_fast_sma: float,
        close: float,
        fast_sma: float,
        slow_sma: float,
        stochastic_k: float,
        long_stochastic_floor: float,
        short_stochastic_ceiling: float,
    ) -> int:
        """Return 1 for long, -1 for short, or 0 for no source signal."""
        crossed_above = previous_close <= previous_fast_sma and close > fast_sma
        if crossed_above and fast_sma > slow_sma and stochastic_k > long_stochastic_floor:
            return 1
        crossed_below = previous_close >= previous_fast_sma and close < fast_sma
        if crossed_below and fast_sma < slow_sma and stochastic_k < short_stochastic_ceiling:
            return -1
        return 0

    def _exit_decision(
        self,
        *,
        side: int,
        entry_price: float,
        high: float,
        low: float,
        close: float,
        breakeven_armed: bool,
    ) -> tuple[str | None, bool]:
        """Return an exit reason and whether breakeven becomes armed next bar."""
        stop_fraction = self.config.stop_loss_percent / 100.0
        target_fraction = self.config.take_profit_percent / 100.0
        trigger_fraction = self.config.breakeven_trigger_percent / 100.0
        if side > 0:
            stop = entry_price if breakeven_armed else entry_price * (1.0 - stop_fraction)
            if low <= stop:
                return "stop", False
            if high >= entry_price * (1.0 + target_fraction):
                return "take_profit", False
            return None, close >= entry_price * (1.0 + trigger_fraction)
        stop = entry_price if breakeven_armed else entry_price * (1.0 + stop_fraction)
        if high >= stop:
            return "stop", False
        if low <= entry_price * (1.0 - target_fraction):
            return "take_profit", False
        return None, close <= entry_price * (1.0 - trigger_fraction)

    def _position_state(self) -> tuple[int, float | None]:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0, None
        side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
        return side, float(positions[0].avg_px_open)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: int, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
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
        self._pending_entry_direction = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_stochastic.clear()
        self._stochastic_k_values.clear()
        self._breakeven_side = 0
        self._pending_entry_direction = 0
        self._exit_pending = False
