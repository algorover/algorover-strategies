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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-point-supertrend"


@dataclass(frozen=True)
class PivotSupertrendValue:
    """Values emitted after one source bar, including confirmed flip signals."""

    center: float | None
    trailing_stop: float | None
    trend: int
    buy_signal: bool
    sell_signal: bool


class PivotPointSupertrendState:
    """Reproduce the FMZ Pine v4 pivot-point Supertrend bar by bar."""

    def __init__(self, pivot_period: int, atr_factor: float, atr_period: int) -> None:
        if pivot_period <= 0:
            raise ValueError("Pivot period must be positive")
        if atr_factor <= 0:
            raise ValueError("ATR factor must be positive")
        if atr_period <= 0:
            raise ValueError("ATR period must be positive")
        self.pivot_period = pivot_period
        self.atr_factor = atr_factor
        self.atr_period = atr_period
        self.highs: deque[float] = deque(maxlen=2 * pivot_period + 1)
        self.lows: deque[float] = deque(maxlen=2 * pivot_period + 1)
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.previous_close: float | None = None
        self.atr: float | None = None
        self.center: float | None = None
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> PivotSupertrendValue:
        """Consume one bar and return the current line and same-bar flip signals."""
        previous_close = self.previous_close
        self.previous_close = close
        self.highs.append(high)
        self.lows.append(low)

        pivot = self._confirmed_pivot()
        if pivot is not None:
            self.center = pivot if self.center is None else (self.center * 2.0 + pivot) / 3.0

        true_range = high - low
        if previous_close is not None:
            true_range = max(
                true_range,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) == self.atr_period:
                self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        if self.center is None or self.atr is None:
            return PivotSupertrendValue(None, None, self.trend, False, False)

        upper_band = self.center - self.atr_factor * self.atr
        lower_band = self.center + self.atr_factor * self.atr
        previous_up = self.trend_up
        previous_down = self.trend_down
        previous_trend = self.trend

        if previous_close is not None and previous_up is not None and previous_close > previous_up:
            self.trend_up = max(upper_band, previous_up)
        else:
            self.trend_up = upper_band
        if previous_close is not None and previous_down is not None and previous_close < previous_down:
            self.trend_down = min(lower_band, previous_down)
        else:
            self.trend_down = lower_band

        # Pine compares the close with the prior bands, then carries its prior trend.
        if previous_down is not None and close > previous_down:
            self.trend = 1
        elif previous_up is not None and close < previous_up:
            self.trend = -1
        trailing_stop = self.trend_up if self.trend == 1 else self.trend_down
        return PivotSupertrendValue(
            center=self.center,
            trailing_stop=trailing_stop,
            trend=self.trend,
            buy_signal=self.trend == 1 and previous_trend == -1,
            sell_signal=self.trend == -1 and previous_trend == 1,
        )

    def _confirmed_pivot(self) -> float | None:
        """Return the newly confirmed pivot, preferring a high as Pine does."""
        if len(self.highs) < self.highs.maxlen:
            return None
        period = self.pivot_period
        highs = tuple(self.highs)
        lows = tuple(self.lows)
        pivot_high = highs[period]
        pivot_low = lows[period]
        high_confirmed = (
            pivot_high >= max(highs[:period])
            and pivot_high > max(highs[period + 1 :])
        )
        low_confirmed = (
            pivot_low <= min(lows[:period])
            and pivot_low < min(lows[period + 1 :])
        )
        if high_confirmed:
            return pivot_high
        if low_confirmed:
            return pivot_low
        return None

    def reset(self) -> None:
        """Clear all rolling state while preserving configured parameters."""
        self.__init__(self.pivot_period, self.atr_factor, self.atr_period)


class PivotPointSupertrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 363829 configuration using its representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 3
    atr_factor: PositiveFloat = 2.0
    atr_period: PositiveInt = 6
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00007336


class PivotPointSupertrendStrategy(Strategy):
    """Trade both directions when the FMZ pivot-point Supertrend flips.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the legacy fixed
    1-unit quantity and its doubled reversal order). A flip against an open position
    closes reduce-only first; the new side opens only in ``on_position_closed`` once flat
    with nothing pending. The source only reverses, so ``stop_loss_pct`` closes when a
    completed bar breaches that distance from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits
    latch until flat with nothing pending.
    """

    def __init__(self, config: PivotPointSupertrendStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.indicator = PivotPointSupertrendState(
            config.pivot_period,
            config.atr_factor,
            config.atr_period,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        value = self.indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
        if self._has_pending_orders():
            return
        price = bar.close.as_double()
        if value.buy_signal:
            self._signal(OrderSide.BUY, price)
        elif value.sell_signal:
            self._signal(OrderSide.SELL, price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

    def _signal(self, side: OrderSide, price: float) -> None:
        """Enter when flat; close first when reversing an existing net position."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._flip(side, price)
        else:
            self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the open position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self._exit_pending = False
        self._deferred_entry = None
