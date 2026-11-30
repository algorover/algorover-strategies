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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-supertrend-dual-filter-bracket"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineSupertrend:
    """Pine v5 ``ta.supertrend(factor, atrPeriod)`` with Wilder ATR seed."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close

        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return direction

    def reset(self) -> None:
        self.__init__(self.atr_period, self.factor)


class SmaSupertrendDualFilterBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 30
    atr_length: PositiveInt = 7
    supertrend_factor: PositiveFloat = 2.0
    stop_range_pct: PositiveFloat = 1.0
    take_profit_range_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaSupertrendDualFilterBracket(Strategy):
    """SMA crossover filtered by SuperTrend with bar-range bracket.

    FMZ index 3550 — Dual-Filter-Index-Fund-Strategy-Based-on-Moving-Averages-and-Supertrend-Indicator.md.
    Long on ``crossover(fast, slow)`` with ``direction > 0``; short on crossunder with
    ``direction < 0``. Brackets at entry bar: stop ``low - 1%*(H-L)``, take-profit
    ``high + 2%*(H-L)`` for longs (symmetric for shorts). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side (with the bracket computed
    on its signal bar) only in ``on_position_closed`` once flat with nothing pending. The
    frozen signal-bar bracket stop is the loss exit; its bar range is not recoverable after
    a restart, so a position without bracket state is closed. Every exit cancels open
    orders and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SmaSupertrendDualFilterBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.01 <= config.stop_range_pct <= 100.0:
            raise ValueError("stop_range_pct must be between 0.01 and 100")
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._entry_bracket: tuple[float, float] | None = None
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._supertrend = _PineSupertrend(int(config.atr_length), float(config.supertrend_factor))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._stop_price <= 0.0:
            # No bracket state (e.g. restart; the signal-bar range is not recoverable): exit.
            self._clear_bracket()
            self._latch_exit(True)
            return
        if signals is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if in_position:
            if is_long:
                stop_hit = self._stop_price > 0.0 and low <= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            else:
                stop_hit = self._stop_price > 0.0 and high >= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
            if stop_hit or tp_hit:
                self._clear_bracket()
                self._latch_exit(True)
                return

        if self._has_pending():
            return
        long_sig, short_sig = signals
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        self._entry_bracket = self._bracket_levels(side, close, high, low)
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, close: float) -> None:
        """Source entry: order plus the bracket computed on the signal bar."""
        self._enter(side, close)
        if self._entry_bracket is not None:
            self._stop_price, self._take_profit_price = self._entry_bracket
            self._entry_bracket = None

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        direction = self._supertrend.update(high, low, close)
        if (
            not self._fast.initialized
            or not self._slow.initialized
            or direction is None
            or prev_fast is None
            or prev_slow is None
        ):
            if self._fast.initialized and self._slow.initialized:
                self._prev_fast = float(self._fast.value)
                self._prev_slow = float(self._slow.value)
            return None

        fast = float(self._fast.value)
        slow = float(self._slow.value)
        long_sig = short_sig = False
        if trade:
            long_sig = crossed_over(prev_fast, prev_slow, fast, slow) and direction > 0
            short_sig = crossed_under(prev_fast, prev_slow, fast, slow) and direction < 0
        self._prev_fast = fast
        self._prev_slow = slow
        return long_sig, short_sig

    def _bracket_levels(self, side: OrderSide, close: float, high: float, low: float) -> tuple[float, float]:
        del close
        bar_range = high - low
        stop_pct = float(self.config.stop_range_pct) / 100.0
        take_pct = float(self.config.take_profit_range_pct) / 100.0
        if side == OrderSide.BUY:
            return low - bar_range * stop_pct, high + bar_range * take_pct
        return high + bar_range * stop_pct, low - bar_range * take_pct

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._supertrend.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
        self._entry_bracket = None
