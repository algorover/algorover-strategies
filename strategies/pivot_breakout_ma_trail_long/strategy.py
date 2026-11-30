from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-breakout-ma-trail-long"


class _PivotLevels:
    """Pine ``pivothigh/pivotlow(3, 3)`` with ``valuewhen`` level tracking."""

    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self.buy_level: float | None = None
        self.stop_level: float | None = None

    def update(self, high: float, low: float, stop_buffer_pct: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        if highs[center] >= max(highs[:center] + highs[center + 1 :]):
            pivot_high = highs[center]
            self.buy_level = pivot_high * (1.0 + stop_buffer_pct)
        if lows[center] <= min(lows[:center] + lows[center + 1 :]):
            pivot_low = lows[center]
            self.stop_level = pivot_low * (1.0 - stop_buffer_pct)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.buy_level = None
        self.stop_level = None


class PivotBreakoutMaTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 3
    pivot_right: PositiveInt = 3
    use_ma_filter: bool = True
    ma_period: PositiveInt = 50
    stop_buffer_pct: float = 0.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotBreakoutMaTrailLong(Strategy):
    """Pivot-high buy-stop entry with pivot-low trailing stop and SMA filter.

    FMZ index 3575 (基于突破追踪止损的趋势策略Trend-Following-Strategy-Based-on-Breakout-and-Trailing-Stop-Loss.md).
    Executable Pine: long buy-stop at last pivot high (optional buffer), exit when low breaches
    the latest pivot low (trailing), optional SMA(50) filter. Date-range inputs are omitted.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. The managed capital fraction
    replaces Pine percent-of-equity sizing. Default MA type is SMA; Pine's unused EMA option
    is omitted. Buy-stop / exit-stop fills are bar-approximated with ``high/low``
    touches and market orders.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); only one long position is
    held and no opening is sent while a position or pending order exists. The trailing
    pivot-low stop is not anchored to the fill (and is absent before the first pivot
    low), so a ``stop_loss_pct`` loss exit from the actual average fill
    (``avg_px_open``) is checked on every completed bar; both exits cancel open orders
    and close reduce-only, latching until flat with nothing pending. A net position
    without a strategy position record is closed through the same latch.

    Review 2026-08-17: stop-order touches use ``>=`` / ``<=`` (Pine ``stop=``).
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: PivotBreakoutMaTrailLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if not 0.0 <= config.stop_buffer_pct < 100.0:
            raise ValueError("stop_buffer_pct must be at least 0 and below 100")
        self._exit_pending = False
        self._deferred_entry = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotLevels(int(config.pivot_left), int(config.pivot_right))
        self._ma = SimpleMovingAverage(int(config.ma_period))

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
        levels = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_level = levels["stop_level"] if levels is not None else None
        exit_now = in_position and not self._exit_pending and (
            (is_long and stop_level is not None and low <= stop_level)
            or self._stop_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            in_position = False
        if levels is None or self._has_pending() or in_position:
            return

        buy_level = levels["buy_level"]
        if buy_level is None:
            return
        ma_ok = not self.config.use_ma_filter or buy_level > levels["ma"]
        if ma_ok and high >= buy_level:
            self._enter(OrderSide.BUY, close)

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        buffer_pct = float(self.config.stop_buffer_pct) / 100.0
        self._pivots.update(high, low, buffer_pct)
        self._ma.update_raw(close)
        if not self._ma.initialized:
            return None
        if not trade:
            return None
        return {
            "buy_level": self._pivots.buy_level,
            "stop_level": self._pivots.stop_level,
            "ma": float(self._ma.value),
        }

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pivots.reset()
        self._ma.reset()
