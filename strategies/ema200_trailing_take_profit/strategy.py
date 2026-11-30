from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    return previous_fast <= previous_slow and fast > slow


def _crossed_under(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    return previous_fast >= previous_slow and fast < slow


class _WilderAtr:
    """Pine-compatible true range with Wilder's RMA smoothing."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._previous_close: float | None = None
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
            return self.value
        self.value = ((self._period - 1) * self.value + true_range) / self._period
        return self.value


@dataclass(frozen=True)
class _SignalState:
    long_entry: bool
    short_entry: bool
    long_limit: float
    short_limit: float


STRATEGY_SLUG = "ema200-trailing-take-profit"


class Ema200TrailingTakeProfitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_period: PositiveInt = 14
    slow_sma_period: PositiveInt = 28
    ema_period: PositiveInt = 200
    atr_length: PositiveInt = 7
    atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186057
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class Ema200TrailingTakeProfit(Strategy):
    """SMA crossover entries with an EMA trend filter and moving ATR limits.

    This is a bar-close port of FMZ strategy 438046. Long entries require the
    SMA 14 to cross above SMA 28 while close is above EMA 200. Short entries
    mirror that rule. While a position is open, the next bar uses a profit
    limit based on the prior high or low and the current Wilder ATR. The source
    does not submit a stop-loss order despite its translated title.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot; ``order_fraction`` replaces the source fixed
    1-unit quantity. An opposite signal closes reduce-only first and opens in
    ``on_position_closed`` only when flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry; it and the profit
    limit cancel open orders and latch until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    flip, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema200TrailingTakeProfitConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_sma = SimpleMovingAverage(int(config.fast_sma_period))
        self._slow_sma = SimpleMovingAverage(int(config.slow_sma_period))
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._atr = _WilderAtr(int(config.atr_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._active_limit = 0.0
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
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        high = bar.high.as_double()
        low = bar.low.as_double()

        # A limit computed after the prior close is eligible during this bar.
        limit_hit = (is_long and self._active_limit > 0.0 and high >= self._active_limit) or (
            is_short and self._active_limit > 0.0 and low <= self._active_limit
        )
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)

        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or limit_hit or stop_hit:
            self._active_limit = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None:
            return

        if is_long:
            self._active_limit = state.long_limit
        elif is_short:
            self._active_limit = state.short_limit

        if self._has_pending():
            return
        close = bar.close.as_double()
        if state.long_entry and not is_long:
            side = OrderSide.BUY
        elif state.short_entry and not is_short:
            side = OrderSide.SELL
        else:
            return
        self._active_limit = 0.0
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> _SignalState | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_high = self._previous_high
        prior_low = self._previous_low
        self._fast_sma.update_raw(close)
        self._slow_sma.update_raw(close)
        self._ema.update_raw(close)
        atr = self._atr.update(high, low, close)
        self._previous_high = high
        self._previous_low = low

        if not all(indicator.initialized for indicator in (self._fast_sma, self._slow_sma, self._ema)):
            return None
        fast = float(self._fast_sma.value)
        slow = float(self._slow_sma.value)
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._previous_fast = fast
        self._previous_slow = slow
        if previous_fast is None or previous_slow is None or atr is None:
            return None

        long_entry = _crossed_over(previous_fast, previous_slow, fast, slow) and close > float(
            self._ema.value
        )
        short_entry = _crossed_under(previous_fast, previous_slow, fast, slow) and close < float(
            self._ema.value
        )
        distance = float(self.config.atr_multiplier) * atr
        long_limit = prior_high + distance if prior_high is not None else 0.0
        short_limit = prior_low - distance if prior_low is not None else 0.0
        if not trade:
            return None
        return _SignalState(long_entry, short_entry, long_limit, short_limit)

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
