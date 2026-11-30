from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


Signal = Literal["LONG", "SHORT"]


def macd_cross_signal(previous_histogram: float, histogram: float) -> Signal | None:
    """Return the source signal for a MACD histogram zero crossing."""
    if previous_histogram <= 0.0 and histogram > 0.0:
        return "LONG"
    if previous_histogram >= 0.0 and histogram < 0.0:
        return "SHORT"
    return None


def next_martingale_state(
    net_profit: float,
    last_trade_result: float,
    size_multiplier: float,
    count: int,
    multiplier: float,
    max_count: int,
) -> tuple[float, int]:
    """Return the next managed-size multiplier and count after one evaluation."""
    if net_profit < last_trade_result:
        if count < max_count:
            return size_multiplier * multiplier, count + 1
        return 1.0, 0
    return 1.0, 0


def exit_triggered(
    side: int,
    close: float,
    entry_price: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> bool:
    """Return whether the close reaches the source take-profit or stop-loss."""
    if side > 0:
        ratio = close / entry_price
    else:
        ratio = entry_price / close
    return ratio >= 1.0 + take_profit_pct or ratio <= 1.0 - stop_loss_pct


class _Macd:
    """Compute the standard three-EMA MACD used by the Pine source."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.histogram = 0.0
        self.previous_histogram: float | None = None

    @property
    def initialized(self) -> bool:
        return self.signal.initialized and self.previous_histogram is not None

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return

        macd = self.fast.value - self.slow.value
        self.signal.update_raw(macd)
        if not self.signal.initialized:
            return

        next_histogram = macd - self.signal.value
        if self.previous_histogram is None:
            self.previous_histogram = next_histogram
        else:
            self.previous_histogram = self.histogram
        self.histogram = next_histogram

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.histogram = 0.0
        self.previous_histogram = None


class AdvancedMacdLimitedMartingaleConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ strategy 451072."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 15
    slow_period: PositiveInt = 30
    signal_period: PositiveInt = 9
    take_profit_pct: PositiveFloat = 0.01
    stop_loss_pct: PositiveFloat = 0.01
    martingale_multiplier: PositiveFloat = 2.0
    max_martingale_count: PositiveInt = 3
    warmup_days: PositiveInt = 2


class AdvancedMacdLimitedMartingale(Strategy):
    """Run the bar-close MACD and limited Martingale behavior from FMZ 451072."""

    def __init__(self, config: AdvancedMacdLimitedMartingaleConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast period must be less than the slow period")

        self.instrument: Instrument | None = None
        self.indicator = _Macd(
            config.fast_period,
            config.slow_period,
            config.signal_period,
        )
        if (
            float(config.order_fraction)
            * float(config.martingale_multiplier) ** int(config.max_martingale_count)
            > float(config.max_total_exposure_fraction)
        ):
            raise ValueError(
                "maximum Martingale order fraction must be <= max_total_exposure_fraction",
            )

        self.current_size_multiplier = 1.0
        self.martingale_count = 0
        self.net_profit = 0.0
        self.last_trade_result = 0.0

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
            self.indicator.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self.indicator.update_raw(bar.close.as_double())
        if self.indicator.initialized and not self._has_pending_orders():
            assert self.indicator.previous_histogram is not None
            signal = macd_cross_signal(
                self.indicator.previous_histogram,
                self.indicator.histogram,
            )
            if signal is not None:
                self.last_trade_result = self.net_profit
                self._enter(signal, bar.close.as_double())

            if not self._has_pending_orders():
                self._close_at_threshold(bar.close.as_double())

        self.current_size_multiplier, self.martingale_count = next_martingale_state(
            self.net_profit,
            self.last_trade_result,
            self.current_size_multiplier,
            self.martingale_count,
            float(self.config.martingale_multiplier),
            int(self.config.max_martingale_count),
        )

    def on_position_closed(self, event) -> None:
        """Accumulate realized profit used by the source Martingale comparison."""
        if event.instrument_id == self.config.instrument_id:
            self.net_profit += event.realized_pnl.as_double()

    def _open_position(self):
        """Return the current strategy position, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, signal: Signal, price: float) -> None:
        """Submit a market order targeting the signaled side, reversing when needed."""
        assert self.instrument is not None
        side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
        position = self._open_position()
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
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                strategy_size_multiplier=self.current_size_multiplier,
            )
        except OrderSizingError as exc:
            self._log_sizing_rejection(exc)
            return
        target_quantity = decision.raw_quantity
        if position is not None:
            already_targeted = position.is_long if signal == "LONG" else position.is_short
            if already_targeted:
                return
            target_quantity += position.quantity.as_double()

        try:
            quantity = round_order_quantity(
                raw_quantity=target_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            self._log_sizing_rejection(exc)
            return

        emit_order_sizing_approved(
            strategy_slug="advanced_macd_limited_martingale",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "strategy_size_multiplier": self.current_size_multiplier,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_order_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
                "max_equivalent_leverage": decision.max_equivalent_leverage,
            },
        )

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _log_sizing_rejection(self, exc: OrderSizingError) -> None:
        emit_order_sizing_rejection(
            strategy_slug="advanced_macd_limited_martingale",
            error=exc,
            instrument_id=str(self.config.instrument_id),
        )

    def _close_at_threshold(self, close: float) -> None:
        position = self._open_position()
        if position is None:
            return

        side = 1 if position.is_long else -1
        if exit_triggered(
            side,
            close,
            position.avg_px_open,
            float(self.config.take_profit_pct),
            float(self.config.stop_loss_pct),
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self.current_size_multiplier = 1.0
        self.martingale_count = 0
        self.net_profit = 0.0
        self.last_trade_result = 0.0
