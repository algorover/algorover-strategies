from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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


PositionSide = Literal[-1, 0, 1]

STRATEGY_SLUG = "mfi-ma-reversal"


class MoneyFlowIndex:
    """Calculate Pine v4 MFI from the supplied source and bar volume."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._positive: deque[float] = deque(maxlen=period)
        self._negative: deque[float] = deque(maxlen=period)
        self._previous_source: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, source: float, volume: float) -> None:
        raw_flow = source * volume
        positive = raw_flow if self._previous_source is not None and source > self._previous_source else 0.0
        negative = raw_flow if self._previous_source is not None and source < self._previous_source else 0.0
        self._positive.append(positive)
        self._negative.append(negative)
        self._previous_source = source
        if len(self._positive) < self.period:
            self.value = None
            return
        positive_sum = sum(self._positive)
        negative_sum = sum(self._negative)
        if negative_sum == 0.0:
            self.value = 100.0 if positive_sum > 0.0 else 50.0
        elif positive_sum == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + positive_sum / negative_sum)

    def reset(self) -> None:
        self.value = None
        self._positive.clear()
        self._negative.clear()
        self._previous_source = None


class SimpleMovingAverage:
    """Calculate a fixed-length simple moving average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> None:
        self._values.append(value)
        self.value = sum(self._values) / self.period if len(self._values) == self.period else None

    def reset(self) -> None:
        self.value = None
        self._values.clear()


def reversal_signal(
    *,
    previous_mfi: float | None,
    open_price: float,
    high: float,
    low: float,
    close: float,
    moving_average: float | None,
    overbought: float,
    oversold: float,
    body_ratio: float,
    use_ma_filter: bool,
) -> PositionSide:
    """Return the source signal for one confirmed bar."""
    if previous_mfi is None:
        return 0
    bar_range = high - low
    body_is_large = abs(close - open_price) > bar_range * body_ratio
    if not body_is_large:
        return 0
    ma_ready = moving_average is not None
    if previous_mfi == overbought and close > open_price:
        if not use_ma_filter or (ma_ready and close > moving_average):
            return 1
    if previous_mfi == oversold and close < open_price:
        if not use_ma_filter or (ma_ready and close <= moving_average):
            return -1
    return 0


class MfiMaReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ 436756 defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_take_profit_pct: float = 1.0
    short_take_profit_pct: float = 1.0
    long_stop_loss_pct: float = 0.5
    short_stop_loss_pct: float = 0.5
    mfi_period: PositiveInt = 3
    overbought: float = 100.0
    oversold: float = 0.0
    body_ratio: PositiveFloat = 0.5
    use_ma_filter: bool = True
    ma_period: PositiveInt = 80
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734


class MfiMaReversalStrategy(Strategy):
    """Trade previous-bar MFI extremes with candle and moving-average confirmation.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. A reversal cancels the protective orders, closes the
    open side reduce-only first and opens the new side in ``on_position_closed`` only
    when the account is flat with no pending opening order. Venue stop/target orders
    are rebuilt from the actual average entry price whenever an open position has none
    (e.g. after a restart); a net position without a strategy record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces the fixed
    1-unit quantity), close-then-open reversals and protective-order rebuild.
    """

    def __init__(self, config: MfiMaReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_take_profit_pct", "short_take_profit_pct",
                     "long_stop_loss_pct", "short_stop_loss_pct"):
            if not 0.01 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.mfi = MoneyFlowIndex(config.mfi_period)
        self.moving_average = SimpleMovingAverage(config.ma_period)
        self._previous_mfi: float | None = None
        self._deferred_entry: tuple[PositionSide, float] | None = None
        self._last_close = 0.0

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
        self._ensure_protection()

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        self._ensure_protection()
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.mfi.update(close, bar.volume.as_double())
        self.moving_average.update(close)
        signal = reversal_signal(
            previous_mfi=self._previous_mfi,
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            moving_average=self.moving_average.value,
            overbought=self.config.overbought,
            oversold=self.config.oversold,
            body_ratio=self.config.body_ratio,
            use_ma_filter=self.config.use_ma_filter,
        )
        self._previous_mfi = self.mfi.value
        self._last_close = close
        if allow_orders and signal != 0 and signal != self._current_side():
            self._submit_market_target(signal)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_target(self, target: PositionSide) -> None:
        """Open from flat, or close the opposite side first and open once flat."""
        if self._deferred_entry is not None or self._has_pending_entry():
            return
        price = self._last_close
        if self._current_side() != 0:
            # Never size the new side while the old side is still open.
            self._deferred_entry = (target, price)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(target, price)

    def _enter(self, target: PositionSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _has_pending_entry(self) -> bool:
        """Return whether a non-reduce-only (opening) order is open or in flight."""
        orders = list(self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )) + list(self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))
        return any(not order.is_reduce_only for order in orders)

    def _ensure_protection(self) -> None:
        """Rebuild missing stop/target orders from avg_px_open, or close an unowned position."""
        if self.instrument is None or self._current_side() == 0 or self._deferred_entry is not None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        orders = list(self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )) + list(self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))
        if not any(order.is_reduce_only for order in orders):
            self._replace_protective_orders()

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

    def _replace_protective_orders(self) -> None:
        """Attach source-percentage stop and target orders to the open net position."""
        if self.instrument is None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        self.cancel_all_orders(self.config.instrument_id)
        total_quantity = sum(position.quantity.as_double() for position in positions)
        entry_price = sum(
            position.avg_px_open * position.quantity.as_double() for position in positions
        ) / total_quantity
        side = self._current_side()
        if side == 1:
            exit_side = OrderSide.SELL
            stop_price = entry_price * (1.0 - self.config.long_stop_loss_pct / 100.0)
            target_price = entry_price * (1.0 + self.config.long_take_profit_pct / 100.0)
        else:
            exit_side = OrderSide.BUY
            stop_price = entry_price * (1.0 + self.config.short_stop_loss_pct / 100.0)
            target_price = entry_price * (1.0 - self.config.short_take_profit_pct / 100.0)
        quantity = self.instrument.make_qty(total_quantity, round_down=True)
        stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        target = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=self.instrument.make_price(target_price),
            reduce_only=True,
        )
        self.submit_order(stop)
        self.submit_order(target)

    def on_position_opened(self, event) -> None:
        self._replace_protective_orders()

    def on_position_changed(self, event) -> None:
        self._replace_protective_orders()

    def on_position_closed(self, event) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._current_side() != 0 or self._has_pending_entry():
            return
        self._enter(target, price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.mfi.reset()
        self.moving_average.reset()
        self._previous_mfi = None
        self._deferred_entry = None
        self._last_close = 0.0
