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


STRATEGY_SLUG = "qullamaggie-pivot-ma-trail-long"


class _PivotLevels:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self.buy_level: float | None = None
        self.stop_define: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        if highs[center] >= max(highs[:center] + highs[center + 1 :]):
            self.buy_level = highs[center]
        if lows[center] <= min(lows[:center] + lows[center + 1 :]):
            self.stop_define = lows[center]

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.buy_level = None
        self.stop_define = None


class QullamaggiePivotMaTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 3
    pivot_right: PositiveInt = 3
    ma1_length: PositiveInt = 10
    ma2_length: PositiveInt = 20
    ma3_length: PositiveInt = 50
    use_ma_filter: bool = True
    trail_ma_choice: PositiveInt = 1
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QullamaggiePivotMaTrailLong(Strategy):
    """Pivot-high breakout long with pivot-low stop and MA trail after profit.

    FMZ index 5122 (突破追踪止损V2策略Qullamaggie-Breakout-V2-Strategy.md). Pine on
    daily bars: optional SMA(50) filter, ``crossover(high, buyLevel)`` entry,
    pivot-low stop until ``inProfit``, then sticky stop plus MA crossunder trail.
    ADR filter omitted (Pine default off). Source ``period: 1d`` maps to
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: initial port.
    Changelog 2026-08-20: Pine ``strategy.entry(..., stop=buyLevel)`` fills on
    ``high >= buyLevel``, not ``crossover(high, buyLevel)`` (REAL_BUG).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source pivot-low stop (and MA trail) is the
    loss exit. A swing level cannot be rebuilt from a preset distance, so a long position
    without recorded entry/stop state (e.g. after a restart) or without a strategy position
    record is closed. Stop exits latch until flat with nothing pending.
    """

    def __init__(self, config: QullamaggiePivotMaTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.trail_ma_choice not in (1, 2):
            raise ValueError("trail_ma_choice must be 1 or 2")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotLevels(int(config.pivot_left), int(config.pivot_right))
        self._ma1 = SimpleMovingAverage(int(config.ma1_length))
        self._ma2 = SimpleMovingAverage(int(config.ma2_length))
        self._ma3 = SimpleMovingAverage(int(config.ma3_length))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_buy_level: float | None = None
        self._prev_stop_define: float | None = None
        self._prev_close: float | None = None
        self._prev_trail_ma: float | None = None
        self._stop_level: float | None = None
        self._trail_stop_level: float | None = None
        self._entry_price: float | None = None
        self._bars_in_position = 0
        self._bars_since_ma_cross = 10_000
        self._exit_pending = False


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
        prev_low = self._prev_low
        prev_stop_define = self._prev_stop_define
        prev_close = self._prev_close
        prev_trail_ma = self._prev_trail_ma

        levels = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._missing_stop_state()):
            self._latch_exit(is_long)
            return
        if levels is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        buy_level = levels["buy_level"]
        stop_define = levels["stop_define"]
        ma3 = levels["ma3"]
        trail_ma = levels["trail_ma"]

        if is_long:
            self._bars_in_position += 1
            if stop_define is not None:
                in_profit = (
                    self._entry_price is not None
                    and prev_stop_define is not None
                    and self._entry_price <= prev_stop_define
                )
                if not in_profit:
                    self._stop_level = stop_define
                elif self._stop_level is None:
                    self._stop_level = stop_define

            if (
                prev_low is not None
                and prev_trail_ma is not None
                and prev_low >= prev_trail_ma
                and low < trail_ma
            ):
                self._bars_since_ma_cross = 0
                self._trail_stop_level = low

            self._bars_since_ma_cross += 1
            trail_cross = self._bars_in_position > self._bars_since_ma_cross
            if not trail_cross:
                self._trail_stop_level = None

            effective_stop = self._effective_stop(prev_close, trail_ma)
            if effective_stop is None or low <= effective_stop:
                # No pivot stop available means the position is unprotected: close it.
                self._latch_exit(True)
                return

        if self._has_pending() or is_long:
            return

        ma_ok = not self.config.use_ma_filter or (
            buy_level is not None and ma3 is not None and buy_level > ma3
        )
        if ma_ok and buy_level is not None and high >= buy_level:
            self._enter(close)

    def _missing_stop_state(self) -> bool:
        """A long without a strategy record or recorded entry state cannot rebuild its swing stop."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return not positions or self._entry_price is None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_position_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _effective_stop(self, prev_close: float | None, trail_ma: float) -> float | None:
        stop_level = self._stop_level
        trail_stop = self._trail_stop_level
        if stop_level is None:
            return None
        if trail_stop is None:
            return stop_level
        if stop_level > trail_stop:
            return stop_level
        if prev_close is not None and prev_close > trail_stop and prev_close > trail_ma:
            return trail_stop
        return stop_level

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_stop_define = self._pivots.stop_define
        self._pivots.update(high, low)
        self._ma1.update_raw(close)
        self._ma2.update_raw(close)
        self._ma3.update_raw(close)
        if not self._ma3.initialized:
            return None

        trail_ma = float(self._ma1.value) if int(self.config.trail_ma_choice) == 1 else float(
            self._ma2.value
        )
        result = {
            "buy_level": self._pivots.buy_level,
            "stop_define": self._pivots.stop_define,
            "ma3": float(self._ma3.value),
            "trail_ma": trail_ma,
        }

        self._prev_high = high
        self._prev_low = low
        self._prev_buy_level = self._pivots.buy_level
        self._prev_stop_define = prev_stop_define
        self._prev_close = close
        self._prev_trail_ma = trail_ma
        if not trade:
            return None
        return result

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        self._stop_level = self._pivots.stop_define
        self._trail_stop_level = None
        self._bars_in_position = 0
        self._bars_since_ma_cross = 10_000
        return True

    def _reset_position_state(self) -> None:
        self._entry_price = None
        self._stop_level = None
        self._trail_stop_level = None
        self._bars_in_position = 0
        self._bars_since_ma_cross = 10_000

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._pivots.reset()
        self._ma1.reset()
        self._ma2.reset()
        self._ma3.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_buy_level = None
        self._prev_stop_define = None
        self._prev_close = None
        self._prev_trail_ma = None
        self._reset_position_state()
        self._exit_pending = False
