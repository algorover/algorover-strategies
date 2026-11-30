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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


STRATEGY_SLUG = "donchian-atr-close-trail-long"


class DonchianAtrCloseTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enter_period: PositiveInt = 20
    exit_period: PositiveInt = 10
    atr_period: PositiveInt = 20
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianAtrCloseTrailLong(Strategy):
    """Daily Donchian breakout long with close-minus-ATR trailing stop.

    FMZ index 3502 (Breakout-Strategy-Based-on-Turtle-Trading.md). Executable Pine
    defaults to long-only: enter when ``close >= upper[1]`` (20-bar high), exit when
    ``close <= lower[1]`` (10-bar low) or ``close <= (close-atr)[1]``. Narrative
    mentions 2N ATR but code uses 1×ATR subtracted from close each bar. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces fixed qty.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, only while flat with no pending orders. The close-minus-ATR
    trailing stop and the lower-channel exit are the risk exit: they cancel open orders
    and close reduce-only, then latch (keep closing) until the position is actually flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DonchianAtrCloseTrailLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        enter = int(config.enter_period)
        exit_p = int(config.exit_period)
        self._highs_enter: deque[float] = deque(maxlen=enter)
        self._lows_exit: deque[float] = deque(maxlen=exit_p)
        self._prev_close: float | None = None
        self._atr: float | None = None
        self._atr_seed: list[float] = []
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_atr_floor: float | None = None
        self._exit_pending = False
        self._deferred_entry = None  # long-only: never set; cleared by the shared exit latch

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
        levels = self._advance(bar, trade=False)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if levels is None:
            return

        close = bar.close.as_double()
        upper_prev = levels["prev_upper"]
        lower_prev = levels["prev_lower"]
        atr_floor_prev = levels["prev_atr_floor"]

        if is_long:
            stop_hit = atr_floor_prev is not None and close <= atr_floor_prev
            exit_hit = lower_prev is not None and close <= lower_prev
            if stop_hit or exit_hit:
                self._latch_exit(True)
                return

        if self._has_pending():
            return

        break_up = upper_prev is not None and close >= upper_prev
        if break_up and not is_long:
            self._enter(close)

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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        prev_upper = max(self._highs_enter) if len(self._highs_enter) == self._highs_enter.maxlen else None
        prev_lower = min(self._lows_exit) if len(self._lows_exit) == self._lows_exit.maxlen else None
        prev_atr_floor = self._prev_atr_floor

        if self._prev_close is not None:
            true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            period = int(self.config.atr_period)
            if self._atr is None:
                self._atr_seed.append(true_range)
                if len(self._atr_seed) >= period:
                    self._atr = sum(self._atr_seed) / period
            else:
                self._atr = rma_next(self._atr, true_range, period)

        self._highs_enter.append(high)
        self._lows_exit.append(low)
        self._prev_close = close
        if self._atr is None:
            return None

        self._prev_upper = prev_upper
        self._prev_lower = prev_lower
        self._prev_atr_floor = prev_atr_floor
        current_floor = close - self._atr
        result = {
            "prev_upper": self._prev_upper,
            "prev_lower": self._prev_lower,
            "prev_atr_floor": self._prev_atr_floor,
        }
        self._prev_atr_floor = current_floor
        return result

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs_enter.clear()
        self._lows_exit.clear()
        self._prev_close = None
        self._atr = None
        self._atr_seed.clear()
        self._prev_upper = None
        self._prev_lower = None
        self._prev_atr_floor = None
        self._exit_pending = False
