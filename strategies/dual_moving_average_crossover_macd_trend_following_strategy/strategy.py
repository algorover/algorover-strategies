from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Protocol

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-macd-trend-following-strategy"


class _MovingAverage(Protocol):
    initialized: bool
    value: float

    def update_raw(self, value: float) -> None: ...

    def reset(self) -> None: ...


class _SimpleMovingAverage:
    """Minimal rolling mean with the interface used by compiled indicators."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        self._values.append(value)
        self.value = sum(self._values) / len(self._values)
        self.initialized = len(self._values) == self.period

    def reset(self) -> None:
        self._values.clear()
        self.value = 0.0
        self.initialized = False


def fmz_signal(macd: float, signal: float, position: str, direction_mode: str) -> str | None:
    """Return the action produced by the executable PineScript conditions."""
    green = macd > signal and macd > 0.0
    red = macd < signal and macd < 0.0

    if direction_mode == "Long only":
        if position == "LONG" and red:
            return "EXIT"
        if position == "FLAT" and green:
            return "ENTER_LONG"
        return None
    if direction_mode == "Short only":
        if position == "SHORT" and green:
            return "EXIT"
        if position == "FLAT" and red:
            return "ENTER_SHORT"
        return None
    if direction_mode == "Both":
        if green and position != "LONG":
            return "REVERSE_LONG" if position == "SHORT" else "ENTER_LONG"
        if red and position != "SHORT":
            return "REVERSE_SHORT" if position == "LONG" else "ENTER_SHORT"
        return None
    raise ValueError(f"Unsupported direction mode: {direction_mode}")


class DualMovingAverageCrossoverMacdTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-moving-average MACD strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    direction_mode: str = "Long only"
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    source_type: str = "close"
    signal_length: PositiveInt = 9
    sma_source: bool = False
    sma_signal: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.47


class DualMovingAverageCrossoverMacdTrendFollowing(Strategy):
    """Bar-based migration of FMZ strategy 439708.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). A "Both"-mode
    reversal closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.
    """

    def __init__(self, config: DualMovingAverageCrossoverMacdTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.direction_mode not in {"Long only", "Short only", "Both"}:
            raise ValueError(f"Unsupported direction mode: {config.direction_mode}")
        if config.source_type not in {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}:
            raise ValueError(f"Unsupported source type: {config.source_type}")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.fast_ma = self._make_average(config.fast_length, config.sma_source)
        self.slow_ma = self._make_average(config.slow_length, config.sma_source)
        self.signal_ma = self._make_average(config.signal_length, config.sma_signal)
        self.macd = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @staticmethod
    def _make_average(period: int, simple: bool) -> _MovingAverage:
        if simple:
            return _SimpleMovingAverage(period)
        return ExponentialMovingAverage(period)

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        source = self._source_value(bar)
        self.fast_ma.update_raw(source)
        self.slow_ma.update_raw(source)
        if not self.fast_ma.initialized or not self.slow_ma.initialized:
            return

        self.macd = self.fast_ma.value - self.slow_ma.value
        self.signal_ma.update_raw(self.macd)
        if not trade or not self.signal_ma.initialized:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position = self._position()
        stop_hit = position != "FLAT" and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=position == "LONG",
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            position = "FLAT"
        if self._has_pending_orders():
            return

        action = fmz_signal(
            self.macd,
            self.signal_ma.value,
            position,
            self.config.direction_mode,
        )
        close = bar.close.as_double()
        if action == "ENTER_LONG":
            self._submit_entry(OrderSide.BUY, close)
        elif action == "ENTER_SHORT":
            self._submit_entry(OrderSide.SELL, close)
        elif action in ("REVERSE_LONG", "REVERSE_SHORT"):
            # Close the opposite side first; open only once actually flat.
            side = OrderSide.BUY if action == "REVERSE_LONG" else OrderSide.SELL
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "EXIT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False


    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _source_value(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self.config.source_type == "open":
            return open_price
        if self.config.source_type == "high":
            return high
        if self.config.source_type == "low":
            return low
        if self.config.source_type == "hl2":
            return (high + low) / 2.0
        if self.config.source_type == "hlc3":
            return (high + low + close) / 3.0
        if self.config.source_type == "hlcc4":
            return (high + low + close + close) / 4.0
        if self.config.source_type == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return close

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ma.reset()
        self.slow_ma.reset()
        self.signal_ma.reset()
        self.macd = 0.0
        self._exit_pending = False
        self._deferred_entry = None
