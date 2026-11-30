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


STRATEGY_SLUG = "triple-ma-breakout-timed-bracket"


class TripleMaBreakoutTimedBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 5
    medium_length: PositiveInt = 10
    long_length: PositiveInt = 20
    candles_back: PositiveInt = 10
    bars_valid: PositiveInt = 3
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class TripleMaBreakoutTimedBracket(Strategy):
    """Triple SMA stack breakout with bar stop and timed exit.

    FMZ index 3541 (基于移动平均线交叉突破策略Crossing-Moving-Average-Breakout-
    Strategy.md). Executable Pine: aligned SMA(5/10/20) stack plus ``high==highest``
    or ``low==lowest`` gate, then ``crossover/crossunder`` vs prior lookback
    extreme; entry stop at bar low/high; flat after ``bars_valid`` bars since the
    stack entry condition. Default SMA type only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Entries still open only when flat. The source signal-bar stop now cancels open
    orders and latches reduce-only closes until flat with nothing pending; an open
    position without stop state (e.g. after a restart) is closed the same way because
    the signal-bar level cannot be rebuilt.
    """

    def __init__(self, config: TripleMaBreakoutTimedBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not (config.short_length < config.medium_length < config.long_length):
            raise ValueError("MA lengths must satisfy short < medium < long")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short = SimpleMovingAverage(int(config.short_length))
        self._medium = SimpleMovingAverage(int(config.medium_length))
        self._long = SimpleMovingAverage(int(config.long_length))
        window = int(config.candles_back)
        self._highs: deque[float] = deque(maxlen=window)
        self._lows: deque[float] = deque(maxlen=window)
        self._prev_close: float | None = None
        self._prev_last_max_op: float | None = None
        self._prev_last_min_op: float | None = None
        self._bars_since_long_entry = 0
        self._bars_since_short_entry = 0
        self._long_entry_active = False
        self._short_entry_active = False
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar=bar, trade=True)

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        stop_hit = in_position and (
            self._stop_price <= 0.0  # no stop state (restart): exit rather than hold unprotected
            or (is_long and low <= self._stop_price)
            or (is_short and high >= self._stop_price)
        )
        if self._exit_pending or stop_hit:
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        if (
            self._long_entry_active
            and self._bars_since_long_entry >= int(self.config.bars_valid)
            and is_long
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            self._stop_price = 0.0
        if (
            self._short_entry_active
            and self._bars_since_short_entry >= int(self.config.bars_valid)
            and is_short
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            self._stop_price = 0.0

        if self._has_pending():
            return

        flat = not is_long and not is_short
        if state["long_entry"] and flat and state["long_breakout"]:
            if self._enter(OrderSide.BUY, close):
                self._stop_price = low
        elif state["short_entry"] and flat and state["short_breakout"]:
            if self._enter(OrderSide.SELL, close):
                self._stop_price = high

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        last_max_op = self._prev_last_max_op
        last_min_op = self._prev_last_min_op

        self._short.update_raw(close)
        self._medium.update_raw(close)
        self._long.update_raw(close)
        if not (self._short.initialized and self._medium.initialized and self._long.initialized):
            self._prev_close = close
            return None

        short_ma = float(self._short.value)
        medium_ma = float(self._medium.value)
        long_ma = float(self._long.value)

        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < int(self.config.candles_back):
            self._prev_close = close
            if len(self._highs) >= int(self.config.candles_back):
                self._prev_last_max_op = max(self._highs)
                self._prev_last_min_op = min(self._lows)
            return None

        last_max = max(self._highs)
        last_min = min(self._lows)
        long_condition = (
            short_ma > medium_ma > long_ma and high == last_max
        )
        short_condition = (
            short_ma < medium_ma < long_ma and low == last_min
        )
        flat = True
        if trade:
            flat = not self.portfolio.is_net_long(
                self.config.instrument_id
            ) and not self.portfolio.is_net_short(self.config.instrument_id)
        long_entry = long_condition and flat
        short_entry = short_condition and flat

        if long_entry:
            self._bars_since_long_entry = 0
            self._long_entry_active = True
        elif self._long_entry_active:
            self._bars_since_long_entry += 1

        if short_entry:
            self._bars_since_short_entry = 0
            self._short_entry_active = True
        elif self._short_entry_active:
            self._bars_since_short_entry += 1

        long_breakout = (
            last_max_op is not None
            and prev_close is not None
            and prev_close <= last_max_op
            and close > last_max_op
        )
        short_breakout = (
            last_min_op is not None
            and prev_close is not None
            and prev_close >= last_min_op
            and close < last_min_op
        )

        self._prev_last_max_op = max(self._highs)
        self._prev_last_min_op = min(self._lows)
        self._prev_close = close

        if not trade:
            return None

        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_breakout": long_breakout,
            "short_breakout": short_breakout,
        }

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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short.reset()
        self._medium.reset()
        self._long.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_last_max_op = None
        self._prev_last_min_op = None
        self._bars_since_long_entry = 0
        self._bars_since_short_entry = 0
        self._long_entry_active = False
        self._short_entry_active = False
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
