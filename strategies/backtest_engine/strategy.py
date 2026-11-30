from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossover_direction(
    *,
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> str | None:
    """Return the Pine crossover direction for two completed-bar series."""
    if previous_fast <= previous_slow and fast > slow:
        return "LONG"
    if previous_fast >= previous_slow and fast < slow:
        return "SHORT"
    return None


def touched_exit(
    *,
    open_price: float,
    high: float,
    low: float,
    entry_price: float,
    is_long: bool,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> str | None:
    """Return STOP or TARGET when an enabled percentage level is touched.

    If both levels occur in one bar, the result follows TradingView's default
    assumed OHLC path: the extreme closest to the open is visited first.
    """
    if entry_price <= 0.0:
        return None
    if is_long:
        target = entry_price * (1.0 + take_profit_pct / 100.0)
        stop = entry_price * (1.0 - stop_loss_pct / 100.0)
        target_hit = take_profit_pct > 0.0 and high >= target
        stop_hit = stop_loss_pct > 0.0 and low <= stop
        high_result = "TARGET"
        low_result = "STOP"
    else:
        target = entry_price * (1.0 - take_profit_pct / 100.0)
        stop = entry_price * (1.0 + stop_loss_pct / 100.0)
        target_hit = take_profit_pct > 0.0 and low <= target
        stop_hit = stop_loss_pct > 0.0 and high >= stop
        high_result = "STOP"
        low_result = "TARGET"
    if target_hit and stop_hit:
        return high_result if abs(open_price - high) < abs(open_price - low) else low_result
    if target_hit:
        return "TARGET"
    if stop_hit:
        return "STOP"
    return None


class BacktestEngineConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ 50/200 SMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 50
    slow_period: PositiveInt = 200
    long_take_profit_pct: float = 0.0
    long_stop_loss_pct: float = 0.0
    short_take_profit_pct: float = 0.0
    short_stop_loss_pct: float = 0.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 34


class BacktestEngine(Strategy):
    """Bar-based port of the FMZ Backtester v5 sample strategy.

    Signals use completed 4-hour bars. An opposite enabled crossover closes
    the current side and submits the reverse side, matching Pine strategy.entry
    reversal behavior. Zero percentage exits remain disabled.
    """

    def __init__(self, config: BacktestEngineConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        percentages = (
            config.long_take_profit_pct,
            config.long_stop_loss_pct,
            config.short_take_profit_pct,
            config.short_stop_loss_pct,
        )
        if any(value < 0.0 for value in percentages):
            raise ValueError("exit percentages must be >= 0")
        if not config.allow_long and not config.allow_short:
            raise ValueError("enable at least one order direction")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_sma = SimpleMovingAverage(config.fast_period)
        self.slow_sma = SimpleMovingAverage(config.slow_period)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._update_indicators(bar)
        if previous_fast is None or previous_slow is None or not self.slow_sma.initialized:
            return
        if self._has_pending_orders():
            return

        direction = crossover_direction(
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            fast=float(self.fast_sma.value),
            slow=float(self.slow_sma.value),
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()

        # Pine submits the close and opposite entry together on a reversal bar.
        if is_long and direction == "SHORT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            if self.config.allow_short:
                self._enter(OrderSide.SELL, close)
            return
        if is_short and direction == "LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            if self.config.allow_long:
                self._enter(OrderSide.BUY, close)
            return

        if is_long or is_short:
            take_profit_pct = (
                self.config.long_take_profit_pct if is_long else self.config.short_take_profit_pct
            )
            stop_loss_pct = self.config.long_stop_loss_pct if is_long else self.config.short_stop_loss_pct
            entry_price = self._average_entry_price() or self._entry_price
            if touched_exit(
                open_price=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                entry_price=entry_price,
                is_long=is_long,
                take_profit_pct=take_profit_pct,
                stop_loss_pct=stop_loss_pct,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
            return

        if direction == "LONG" and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
        elif direction == "SHORT" and self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_sma.update_raw(close)
        self.slow_sma.update_raw(close)
        if self.fast_sma.initialized and self.slow_sma.initialized:
            self._previous_fast = float(self.fast_sma.value)
            self._previous_slow = float(self.slow_sma.value)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_price = price
        self.submit_order(order)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="backtest-engine",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="backtest-engine",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_sma.reset()
        self.slow_sma.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._entry_price = 0.0
