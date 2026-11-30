from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a WMA with the greatest weight on the newest observation."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible ta.hma for a completed close series."""
    if length < 1:
        raise ValueError("HMA length must be positive")
    half_length = max(1, math.floor(length / 2.0))
    root_length = max(1, math.floor(math.sqrt(length) + 0.5))
    required = length + root_length - 1
    if len(values) < required:
        return None
    synthetic: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        prefix = values[:end]
        fast = weighted_moving_average(prefix, half_length)
        slow = weighted_moving_average(prefix, length)
        assert fast is not None and slow is not None
        synthetic.append(2.0 * fast - slow)
    return weighted_moving_average(synthetic, root_length)


def in_source_session(timestamp: datetime) -> bool:
    """Return whether a UTC bar timestamp is inside the source 10:00-11:01 session."""
    current = timestamp.astimezone(timezone.utc)
    minute_of_day = current.hour * 60 + current.minute
    return 10 * 60 <= minute_of_day <= 11 * 60 + 1


def source_conditions(timestamp: datetime, close: float, hma: float | None) -> tuple[bool, bool]:
    """Return the source Monday entry and Wednesday timed-exit conditions."""
    in_session = in_source_session(timestamp)
    enter_long = timestamp.astimezone(timezone.utc).weekday() == 0 and in_session
    timed_exit = timestamp.astimezone(timezone.utc).weekday() == 2 and in_session
    return enter_long and hma is not None and close < hma, timed_exit


def protective_exit(
    *,
    open_price: float,
    high: float,
    low: float,
    entry_price: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> str | None:
    """Return the first fixed protective level touched within a completed bar.

    When both levels are touched, the TradingView broker-emulator path assumption
    selects the level encountered first from the opening price.
    """
    stop_price = entry_price * (1.0 - stop_loss_pct / 100.0)
    take_price = entry_price * (1.0 + take_profit_pct / 100.0)
    stop_hit = low <= stop_price
    take_hit = high >= take_price
    if stop_hit and take_hit:
        return "TAKE_PROFIT" if abs(open_price - take_price) < abs(open_price - stop_price) else "STOP_LOSS"
    if stop_hit:
        return "STOP_LOSS"
    if take_hit:
        return "TAKE_PROFIT"
    return None


class DynamicHmaMondayExitSignal:
    """Maintain the HMA close history used by the source entry condition."""

    def __init__(self, length: int) -> None:
        root_length = max(1, math.floor(math.sqrt(length) + 0.5))
        self.length = length
        self.closes: deque[float] = deque(maxlen=length + root_length + 2)

    def update(self, close: float) -> float | None:
        """Append one completed close and return the current HMA when warm."""
        self.closes.append(close)
        return hull_moving_average(list(self.closes), self.length)


STRATEGY_SLUG = "dynamic-hma-monday-exit"


class DynamicHmaMondayExitStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 441955 bar, signal, sizing, and fixed-exit configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    hma_length: PositiveInt = 115
    stop_loss_pct: PositiveFloat = 0.8
    take_profit_pct: PositiveFloat = 1.5
    warmup_days: PositiveInt = 11
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.11e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.34e-05


class DynamicHmaMondayExitStrategy(Strategy):
    """Enter long below HMA on Monday and exit by protection or Wednesday.

    Managed runtime: the legacy fixed 1 HYPE order is replaced by one long
    position sized by ``capital_fraction_decision`` against the Runtime
    exposure snapshot. The source stop-loss is measured from the actual average
    fill and latches a reduce-only exit until flat with no pending orders.
    """

    def __init__(self, config: DynamicHmaMondayExitStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec != requested.spec:
            raise ValueError("bar_type must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = DynamicHmaMondayExitSignal(config.hma_length)
        self.entry_price: float | None = None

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
            self.signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        hma = self.signal.update(close)
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        enter_long, timed_exit = source_conditions(timestamp, close, hma)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            self._latch_risk_exit(is_long)
            return
        if is_long:
            average = self._average_entry()
            if average is not None:
                self.entry_price = average
            if self.entry_price is None:
                # Unknown entry price fails closed through the risk-exit latch.
                self._latch_risk_exit(is_long)
                return
            exit_reason = protective_exit(
                open_price=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                entry_price=self.entry_price,
                stop_loss_pct=self.config.stop_loss_pct,
                take_profit_pct=self.config.take_profit_pct,
            )
            if exit_reason == "STOP_LOSS":
                self._latch_risk_exit(is_long)
            elif timed_exit or exit_reason is not None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if enter_long and not self._has_pending_orders():
            self._enter_long(close)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _latch_risk_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        """Submit one managed market entry while preserving the source long-only direction."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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

    def on_position_opened(self, event) -> None:
        self.entry_price = float(event.avg_px_open)

    def on_position_closed(self, event) -> None:
        self.entry_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.signal = DynamicHmaMondayExitSignal(self.config.hma_length)
        self.entry_price = None
