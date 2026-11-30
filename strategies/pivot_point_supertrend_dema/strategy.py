from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "pivot-point-supertrend-dema"


class WilderAverage:
    """Track Pine's RMA seed and recursive updates."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class ExponentialAverage:
    """Track Pine's recursive EMA, initialized from the first source value."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


def combined_signal(close: float, trailing_stop: float | None, dema: float) -> str | None:
    """Return the source's directional signal without adding confirmation filters."""
    if trailing_stop is None:
        return None
    if close > trailing_stop and close > dema:
        return "LONG"
    if close < trailing_stop and close < dema:
        return "SHORT"
    return None


class PivotPointSuperTrendDemaSignal:
    """Convert completed bars into Pivot Point SuperTrend and DEMA signals."""

    def __init__(
        self,
        *,
        pivot_period: int,
        atr_factor: float,
        atr_period: int,
        dema_length: int,
    ) -> None:
        self.pivot_period = pivot_period
        self.atr_factor = atr_factor
        self.window: deque[tuple[float, float]] = deque(maxlen=2 * pivot_period + 1)
        self.atr = WilderAverage(atr_period)
        self.ema1 = ExponentialAverage(dema_length)
        self.ema2 = ExponentialAverage(dema_length)
        self.previous_close: float | None = None
        self.center: float | None = None
        self.trailing_up: float | None = None
        self.trailing_down: float | None = None
        self.trend: int | None = None

    def update(self, *, high: float, low: float, close: float) -> str | None:
        """Update state and return LONG, SHORT, or None for the completed bar."""
        self.window.append((high, low))
        pivot_high, pivot_low = self._confirmed_pivots()
        if pivot_high is not None:
            self.center = pivot_high if self.center is None else (self.center * 2.0 + pivot_high) / 3.0
        if pivot_low is not None:
            self.center = pivot_low if self.center is None else (self.center * 2.0 + pivot_low) / 3.0

        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        atr = self.atr.update(true_range)

        ema1 = self.ema1.update(close)
        ema2 = self.ema2.update(ema1)
        dema = 2.0 * ema1 - ema2

        up = None if self.center is None or atr is None else self.center - self.atr_factor * atr
        down = None if self.center is None or atr is None else self.center + self.atr_factor * atr
        previous_up = self.trailing_up
        previous_down = self.trailing_down
        previous_trend = self.trend

        if previous_trend is None:
            self.trailing_up = up
            self.trailing_down = down
            self.trend = 1 if down is not None and close > down else -1
        else:
            self.trailing_up = self._next_up(up, previous_up)
            self.trailing_down = self._next_down(down, previous_down)
            if previous_down is not None and close > previous_down:
                self.trend = 1
            elif previous_up is not None and close < previous_up:
                self.trend = -1
            else:
                self.trend = previous_trend

        self.previous_close = close
        trailing_stop = self.trailing_up if self.trend == 1 else self.trailing_down
        return combined_signal(close, trailing_stop, dema)

    def _confirmed_pivots(self) -> tuple[float | None, float | None]:
        """Return the center bar after both right-side confirmation windows close."""
        if len(self.window) < self.window.maxlen:
            return None, None
        bars = list(self.window)
        candidate_high, candidate_low = bars[self.pivot_period]
        pivot_high = candidate_high if candidate_high == max(high for high, _ in bars) else None
        pivot_low = candidate_low if candidate_low == min(low for _, low in bars) else None
        return pivot_high, pivot_low

    def _next_up(self, up: float | None, previous_up: float | None) -> float | None:
        if up is None:
            return None
        if previous_up is not None and self.previous_close is not None and self.previous_close > previous_up:
            return max(up, previous_up)
        return up

    def _next_down(self, down: float | None, previous_down: float | None) -> float | None:
        if down is None:
            return None
        if previous_down is not None and self.previous_close is not None and self.previous_close < previous_down:
            return min(down, previous_down)
        return down


class PivotPointSuperTrendDemaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 454332 execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    pivot_period: PositiveInt = 2
    atr_factor: PositiveFloat = 3.0
    atr_period: PositiveInt = 10
    dema_length: PositiveInt = 200
    pip_value: PositiveFloat = 0.0001
    stop_loss_pips: PositiveInt = 15
    take_profit_pips: PositiveInt = 35
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.07670952


class PivotPointSuperTrendDema(Strategy):
    """Trade the combined Pivot Point SuperTrend and DEMA direction from FMZ 454332.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the legacy fixed
    1-unit quantity and its doubled reversal order). A signal against an open position
    closes reduce-only first; the new side opens only in ``on_position_closed`` once flat
    with nothing pending. The source pip stop/target only price the entry and are not
    exits, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotPointSuperTrendDemaConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> PivotPointSuperTrendDemaSignal:
        """Return fresh indicator state for startup and engine resets."""
        return PivotPointSuperTrendDemaSignal(
            pivot_period=self.config.pivot_period,
            atr_factor=self.config.atr_factor,
            atr_period=self.config.atr_period,
            dema_length=self.config.dema_length,
        )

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
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        side = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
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
        if side is not None and not self._has_pending_orders():
            self._signal(side, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

    def _signal(self, side: str, price: float) -> None:
        """Ignore same-side entries; close first when reversing a net position."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        order_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        if is_long or is_short:
            self._flip(order_side, price)
        else:
            self._enter(order_side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        # The source places an immediately executable stop-limit entry around the signal close.
        # A market order preserves that bar-based fill intent; those prices are not protective exits.
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
