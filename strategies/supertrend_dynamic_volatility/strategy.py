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


STRATEGY_SLUG = "supertrend-dynamic-volatility"


class PineAtrState:
    """Calculate Pine true range with either Wilder RMA or rolling SMA."""

    def __init__(self, period: int, use_wilder: bool) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        self.period = period
        self.use_wilder = use_wilder
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Consume one completed bar and return ATR after its seed is ready."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        self.true_ranges.append(true_range)
        if len(self.true_ranges) < self.period:
            return None
        if self.use_wilder and self.value is not None:
            self.value = (self.value * (self.period - 1) + true_range) / self.period
        else:
            self.value = sum(self.true_ranges) / self.period
        return self.value

    def reset(self) -> None:
        """Clear accumulated values without changing the configured mode."""
        self.__init__(self.period, self.use_wilder)


class PineSupertrendState:
    """Reproduce the source Pine v4 SuperTrend assignments bar by bar."""

    def __init__(self, period: int, multiplier: float, use_wilder_atr: bool) -> None:
        if multiplier <= 0:
            raise ValueError("ATR multiplier must be positive")
        self.atr = PineAtrState(period, use_wilder_atr)
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.previous_close: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[int, bool]:
        """Return `(current_trend, flipped)` for one completed source bar."""
        previous_close = self.previous_close
        self.previous_close = close
        atr = self.atr.update(high, low, close)
        if atr is None:
            return self.trend, False

        source = (high + low) / 2.0
        raw_up = source - self.multiplier * atr
        raw_down = source + self.multiplier * atr
        if self.up is None or self.down is None or previous_close is None:
            self.up = raw_up
            self.down = raw_down
            return self.trend, False

        previous_up = self.up
        previous_down = self.down
        self.up = max(raw_up, previous_up) if previous_close > previous_up else raw_up
        self.down = min(raw_down, previous_down) if previous_close < previous_down else raw_down

        previous_trend = self.trend
        if previous_trend == -1 and close > previous_down:
            self.trend = 1
        elif previous_trend == 1 and close < previous_up:
            self.trend = -1
        return self.trend, self.trend != previous_trend

    def reset(self) -> None:
        """Clear SuperTrend bands, direction, and ATR state."""
        self.__init__(self.atr.period, self.multiplier, self.atr.use_wilder)


class SupertrendDynamicVolatilityStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 454742 configuration with its representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    use_wilder_atr: bool = True
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    source_start_ns: PositiveInt = 1_535_760_000_000_000_000
    source_end_ns: PositiveInt = 18_446_744_073_709_551_615
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767095


class SupertrendDynamicVolatilityStrategy(Strategy):
    """Reverse between long and short positions on one-hour SuperTrend flips.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source fixed
    ``quantity`` 1.0 BTC at venue leverage 10 maps to ``order_fraction`` at the
    benchmark-window median close). The source doubled-size reversal order is replaced by
    a reduce-only close first; the new side opens only in ``on_position_closed`` once flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: SupertrendDynamicVolatilityStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.supertrend = PineSupertrendState(
            config.atr_period,
            config.atr_multiplier,
            config.use_wilder_atr,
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        allow_orders = (
            bar.ts_event >= self.config.trade_start_ns
            and self.config.source_start_ns <= bar.ts_event <= self.config.source_end_ns
        )
        self._process_bar(bar, allow_orders=allow_orders)

    def _update(self, bar: Bar) -> tuple[int, bool]:
        return self.supertrend.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        trend, flipped = self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        # Risk exits run on every live bar, including outside the source trading window.
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not allow_orders or not flipped or self._has_pending_orders():
            return
        if (trend == 1 and is_long) or (trend == -1 and is_short):
            return
        side = OrderSide.BUY if trend == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.supertrend.reset()
        self._exit_pending = False
        self._deferred_entry = None
