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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PriceRange = tuple[float, float]


def wave_patterns(history: tuple[PriceRange, ...]) -> tuple[bool, bool]:
    """Return bullish and bearish source patterns from five completed bars."""
    if len(history) != 5:
        raise ValueError("Exactly five completed bars are required")

    wave5, wave4, wave3, wave2, wave1 = history
    bullish = wave3[0] > wave1[0] and wave4[1] > wave2[1] and wave5[0] > wave3[0]
    bearish = wave3[1] < wave1[1] and wave4[0] < wave2[0] and wave5[1] < wave3[1]
    return bullish, bearish


def target_position(
    current_position: int,
    bullish: bool,
    bearish: bool,
    close: float,
    moving_average: float,
) -> int:
    """Return the Pine-compatible target side as negative, flat, or positive."""
    if current_position not in (-1, 0, 1):
        raise ValueError("Current position must be -1, 0, or 1")
    if bullish and bearish:
        return 0
    if bullish:
        if close > moving_average:
            return 1
        return 0 if current_position < 0 else current_position
    if bearish:
        if close < moving_average:
            return -1
        return 0 if current_position > 0 else current_position
    return current_position


STRATEGY_SLUG = "elliott-wave-200-sma"


class ElliottWave200SmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the five-bar wave pattern with an SMA filter."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 51
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class ElliottWave200Sma(Strategy):
    """Preserve the completed-bar signal behavior of FMZ strategy 442813.

    The Pine target side (long, flat, short) is compared with the actual net
    position. Opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot. A reversal closes reduce-only
    first and opens in ``on_position_closed`` only when flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual
    average entry, then latches until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replacing the fixed
    one-unit trade_size, close-then-open reversal, stop_loss_pct loss exit, exit
    latch and reduce-only shutdown close.
    """

    def __init__(self, config: ElliottWave200SmaConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.moving_average = SimpleMovingAverage(config.sma_period)
        self.completed_ranges: deque[PriceRange] = deque(maxlen=5)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_history(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        target = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if target is None or self._has_pending():
            return
        current = 1 if is_long else -1 if is_short else 0
        target = target_position(current, target[0], target[1], target[2], target[3])
        if target == current:
            return
        if in_position:
            self.close_all_positions(trade_id, reduce_only=True)
            if target != 0:
                # Close the opposite side first; open only once actually flat.
                self._deferred_entry = (
                    OrderSide.BUY if target > 0 else OrderSide.SELL, bar.close.as_double(),
                )
            return
        self._enter(OrderSide.BUY if target > 0 else OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool, float, float] | None:
        """Update indicators; return (bullish, bearish, close, sma) when ready."""
        close = bar.close.as_double()
        self.moving_average.update_raw(close)
        result = None
        if self.moving_average.initialized and len(self.completed_ranges) == 5:
            bullish, bearish = wave_patterns(tuple(self.completed_ranges))
            result = (bullish, bearish, close, float(self.moving_average.value))
        self.completed_ranges.append((bar.high.as_double(), bar.low.as_double()))
        return result

    def _update_history(self, bar: Bar) -> None:
        """Warm both the SMA and the five completed-bar pattern window."""
        self.moving_average.update_raw(bar.close.as_double())
        self.completed_ranges.append(
            (bar.high.as_double(), bar.low.as_double())
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.moving_average.reset()
        self.completed_ranges.clear()
        self._exit_pending = False
        self._deferred_entry = None
