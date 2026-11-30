from __future__ import annotations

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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class PriceRange:
    """Persistent Pine ``var`` high-low state without daily resets."""

    high: float
    low: float


def update_running_range(previous: PriceRange | None, high: float, low: float) -> PriceRange:
    """Update highs and lows accumulated from the first bar instead of resetting daily."""
    if high < low:
        raise ValueError("high must be greater than or equal to low")
    if previous is None:
        return PriceRange(high, low)
    return PriceRange(max(previous.high, high), min(previous.low, low))


def fibonacci_levels(price_range: PriceRange) -> tuple[float, float, float, float]:
    """Return the plotted 23.6, 38.2, 61.8, and 78.6 levels, which do not affect signals."""
    width = price_range.high - price_range.low
    if width < 0.0:
        raise ValueError("price range is inverted")
    return tuple(price_range.low + width * ratio for ratio in (0.236, 0.382, 0.618, 0.786))  # type: ignore[return-value]


def moving_average_cross(
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
) -> str | None:
    """Reproduce Pine crossover and crossunder, returning LONG, SHORT, or None."""
    if previous_fast is None or previous_slow is None:
        return None
    if previous_fast <= previous_slow and fast > slow:
        return "LONG"
    if previous_fast >= previous_slow and fast < slow:
        return "SHORT"
    return None


STRATEGY_SLUG = "twenty-four-hour-fibonacci-ma-cross"


class TwentyFourHourFibonacciMaCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 483515 configuration with source moving-average periods 14, 28, and 20."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 14
    slow_period: PositiveInt = 28
    volume_period: PositiveInt = 20
    warmup_days: PositiveInt = 40
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.079


class TwentyFourHourFibonacciMaCross(Strategy):
    """Accumulated extremes and volume are plot-only; close-price SMA crosses drive trades.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source fixed
    quantity of 1 BTC maps to ``order_fraction`` = 1 x 63924.6 (BTCUSDT 1d median close
    2026-05-31..2026-08-29) / (100000 x 10). A reversal closes reduce-only first and opens
    the new side only in ``on_position_closed`` once flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: TwentyFourHourFibonacciMaCrossConfig) -> None:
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
        self.fast = SimpleMovingAverage(config.fast_period)
        self.slow = SimpleMovingAverage(config.slow_period)
        self.volume_ma = SimpleMovingAverage(config.volume_period)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.price_range: PriceRange | None = None
        self.latest_fibonacci: tuple[float, float, float, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signals = self._signals(bar)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None:
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        self.volume_ma.update_raw(bar.volume.as_double())
        self.price_range = update_running_range(
            self.price_range,
            bar.high.as_double(),
            bar.low.as_double(),
        )
        self.latest_fibonacci = fibonacci_levels(self.price_range)
        if not self.fast.initialized or not self.slow.initialized:
            return None
        direction = moving_average_cross(
            self.previous_fast,
            self.previous_slow,
            self.fast.value,
            self.slow.value,
        )
        self.previous_fast = self.fast.value
        self.previous_slow = self.slow.value
        return {"long": direction == "LONG", "short": direction == "SHORT",
                "exit_long": False, "exit_short": False}

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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

        Returns True while the exit is still in progress; no entry on this path.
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.volume_ma.reset()
        self.previous_fast = None
        self.previous_slow = None
        self.price_range = None
        self.latest_fibonacci = None
        self._exit_pending = False
        self._deferred_entry = None
