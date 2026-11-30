from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_equity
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.position import Position
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fair-value-gap-dynamic-risk-fixed-tp"


def detect_fvg_signals(
    *,
    low_two_bars_ago: float,
    high_two_bars_ago: float,
    previous_low: float,
    previous_high: float,
    current_close: float,
    threshold_percent: float,
) -> tuple[bool, bool]:
    """Return the source long and short gap tests in execution order."""
    threshold = current_close * threshold_percent / 100.0
    bullish_gap = abs(low_two_bars_ago - previous_high)
    bearish_gap = abs(previous_low - high_two_bars_ago)
    return bullish_gap > threshold, bearish_gap > threshold


def select_entry_side(long_signal: bool, short_signal: bool) -> OrderSide | None:
    """Return the final side produced by the source's sequential entry calls."""
    if short_signal:
        return OrderSide.SELL
    if long_signal:
        return OrderSide.BUY
    return None


def take_profit_price(
    *,
    average_entry_price: float,
    price_increment: float,
    take_profit_pips: int,
    pip_multiplier: int,
    is_long: bool,
) -> float:
    """Return the fixed target located the configured number of ticks from entry."""
    distance = price_increment * take_profit_pips * pip_multiplier
    return average_entry_price + distance if is_long else average_entry_price - distance


def should_close_for_equity_loss(
    *,
    open_profit: float,
    realized_equity: float,
    stop_loss_percent: float,
) -> bool:
    """Return whether open loss exceeds the source percentage of current equity."""
    current_equity = realized_equity + open_profit
    stop_loss_amount = current_equity * stop_loss_percent / 100.0
    return open_profit < -stop_loss_amount


class FairValueGapDynamicRiskFixedTpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily fair-value-gap strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fvg_threshold_percent: PositiveFloat = 0.5
    take_profit_pips: PositiveInt = 50
    pip_multiplier: PositiveInt = 10
    stop_loss_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 500.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.015026
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.018


class FairValueGapDynamicRiskFixedTp(Strategy):
    """Faithful bar-based migration of FMZ strategy 473391.

    Managed runtime contract: one netting position. The legacy fixed one-unit
    quantity is replaced by the shared capital-fraction decision against the
    Runtime exposure snapshot. A reversal cancels the target, closes reduce-only
    first and opens the new side only once the strategy is flat with no working
    orders (dropped at the next bar). The source equity-relative loss close is
    kept as the loss exit using Runtime current equity; a hit cancels orders and
    latches reduce-only closes until actually flat. A position found without a
    submitted target (e.g. after a restart) has it rebuilt from its average fill.
    """

    def __init__(self, config: FairValueGapDynamicRiskFixedTpConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.bars: deque[Bar] = deque(maxlen=3)
        self.pending_reversal: OrderSide | None = None
        self._exit_pending = False
        self._take_profit_armed = False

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
            self.bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # A reversal that could not open before the next bar is stale.
        self.pending_reversal = None
        self.bars.append(bar)
        position = self._open_position()
        side = self._entry_side()
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(position is not None)
            return
        if position is not None:
            if side is not None:
                same_side = (side == OrderSide.BUY and position.is_long) or (
                    side == OrderSide.SELL and position.is_short
                )
                if not same_side:
                    # Pine submits an opposite entry before evaluating its loss close.
                    self.pending_reversal = side
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    return

            if self._equity_stop_triggered(position, bar):
                self._run_exit_latch(True)
                return
            if not self._take_profit_armed and not self._has_orders():
                # Restart without a recorded target: rebuild it from the average fill.
                self._submit_take_profit(position)
            return

        if side is not None and not self._has_orders():
            self._submit_entry(side)

    def on_position_opened(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        position = self._open_position()
        if position is not None:
            self._submit_take_profit(position)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._take_profit_armed = False
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        side = self.pending_reversal
        if side is None or self._exit_pending:
            return
        if self._open_position() is not None or self._has_orders():
            return
        self.pending_reversal = None
        self._submit_entry(side)

    def _run_exit_latch(self, has_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and self._open_position() is None and not self._has_orders():
            self._exit_pending = False

    def _entry_side(self) -> OrderSide | None:
        if len(self.bars) < 3:
            return None
        two_bars_ago, previous, current = self.bars
        long_signal, short_signal = detect_fvg_signals(
            low_two_bars_ago=two_bars_ago.low.as_double(),
            high_two_bars_ago=two_bars_ago.high.as_double(),
            previous_low=previous.low.as_double(),
            previous_high=previous.high.as_double(),
            current_close=current.close.as_double(),
            threshold_percent=self.config.fvg_threshold_percent,
        )
        return select_entry_side(long_signal, short_signal)

    def _open_position(self) -> Position | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide) -> None:
        assert self.instrument is not None
        bar = self.bars[-1] if self.bars else None
        if bar is None:
            return
        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _submit_take_profit(self, position: Position) -> None:
        assert self.instrument is not None
        self._take_profit_armed = True
        target = take_profit_price(
            average_entry_price=position.avg_px_open,
            price_increment=self.instrument.price_increment.as_double(),
            take_profit_pips=self.config.take_profit_pips,
            pip_multiplier=self.config.pip_multiplier,
            is_long=position.is_long,
        )
        try:
            price = self.instrument.make_price(target)
        except ValueError:
            self.log.warning("Calculated take-profit price is outside instrument limits")
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=position.closing_order_side(),
            quantity=position.quantity,
            price=price,
            reduce_only=True,
        )
        self.submit_order(order)

    def _equity_stop_triggered(self, position: Position, bar: Bar) -> bool:
        assert self.instrument is not None
        close_price = self.instrument.make_price(bar.close.as_double())
        open_profit = position.unrealized_pnl(close_price).as_double()
        try:
            # Runtime current equity (balance plus open profit) minus the open profit.
            equity = account_equity(self.portfolio, venue=self.config.instrument_id.venue)
            realized_equity = equity - open_profit
        except (OrderSizingError, ArithmeticError, AttributeError, TypeError, ValueError):
            realized_equity = self.config.initial_capital
        return should_close_for_equity_loss(
            open_profit=open_profit,
            realized_equity=realized_equity,
            stop_loss_percent=self.config.stop_loss_percent,
        )

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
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
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bars.clear()
        self.pending_reversal = None
        self._exit_pending = False
        self._take_profit_armed = False
