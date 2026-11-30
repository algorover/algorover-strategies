from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "dynamic-ema-crossover-rsi-trend-confirmation"


def update_ema(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-style EMA value, seeded by the first observation."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def crossover_signals(
    *,
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
    rsi: float,
) -> tuple[bool, bool]:
    """Return the source long and short decisions for one completed bar."""
    if previous_fast is None or previous_slow is None:
        return False, False
    long_signal = previous_fast <= previous_slow and fast > slow and rsi > 50.0
    short_signal = previous_fast >= previous_slow and fast < slow and rsi < 50.0
    return long_signal, short_signal


def source_exit_levels(
    *,
    signal_close: float,
    tick_size: float,
    stop_loss_ticks: int,
    take_profit_ratio: float,
) -> tuple[float, float]:
    """Return the literal stop and limit prices used for both source directions."""
    stop_price = signal_close - stop_loss_ticks * tick_size
    limit_price = signal_close + stop_loss_ticks * take_profit_ratio * tick_size
    return stop_price, limit_price


def exit_reason(
    *,
    position_quantity: float,
    bar_high: float,
    bar_low: float,
    stop_price: float,
    limit_price: float,
) -> str | None:
    """Return the first source exit touched by a completed bar."""
    if position_quantity > 0.0:
        if bar_low <= stop_price:
            return "STOP_LOSS"
        if bar_high >= limit_price:
            return "TAKE_PROFIT"
    elif position_quantity < 0.0:
        # The Pine source applies long-oriented prices to shorts as written.
        if bar_high >= stop_price:
            return "STOP_LOSS"
        if bar_low <= limit_price:
            return "TAKE_PROFIT"
    return None


def supported_bar_type(bar_type: BarType) -> bool:
    """Return whether the configured aggregation matches a source timeframe."""
    value = str(bar_type)
    return any(
        marker in value
        for marker in (
            "-15-MINUTE-LAST-EXTERNAL",
            "-1-HOUR-LAST-EXTERNAL",
            "-4-HOUR-LAST-EXTERNAL",
            "-1-DAY-LAST-EXTERNAL",
        )
    )


class DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 50
    slow_ema_period: PositiveInt = 200
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stop_loss_ticks: PositiveInt = 50
    take_profit_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DynamicEmaCrossoverRsiTrendConfirmationStrategy(Strategy):
    """Bar-close implementation of FMZ strategy 489332.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. An
    opposite signal closes the actual position reduce-only first and opens the
    new side only once the strategy is flat with no working orders; a repeated
    same-side signal refreshes the exit levels without resizing. The source
    tick stop-loss and take-profit exits cancel orders and latch reduce-only
    closes of the actual position until flat. After a restart missing exit levels are
    rebuilt from the position's ``avg_px_open``; a position without a strategy record or
    average price is latch-closed.
    """

    def __init__(self, config: DynamicEmaCrossoverRsiTrendConfirmationStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be below slow_ema_period")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        if not supported_bar_type(config.bar_type):
            raise ValueError("bar_type must use a source-supported timeframe")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.fast_ema: float | None = None
        self.slow_ema: float | None = None
        self.active_exit_levels: tuple[float, float] | None = None
        self._pending_exit_levels: dict = {}
        self._pending_reversal: tuple[OrderSide, float, tuple[float, float]] | None = None
        self._exit_pending = False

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
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._update_signal_state(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        position = self._position_sign()
        if self._exit_pending:
            self._run_exit_latch(position)
            return
        if position != 0 and self.active_exit_levels is None and not self._restore_exit_levels():
            self._run_exit_latch(position)
            return
        if not self.rsi.initialized or self._has_pending():
            return
        if position == 0:
            self.active_exit_levels = None

        if position != 0 and self.active_exit_levels is not None:
            stop_price, limit_price = self.active_exit_levels
            reason = exit_reason(
                position_quantity=float(position),
                bar_high=bar.high.as_double(),
                bar_low=bar.low.as_double(),
                stop_price=stop_price,
                limit_price=limit_price,
            )
            if reason is not None:
                self._run_exit_latch(position)
                return

        close = bar.close.as_double()
        if long_signal:
            self._submit_entry_target(OrderSide.BUY, close, position)
        elif short_signal:
            self._submit_entry_target(OrderSide.SELL, close, position)

    def _update_signal_state(self, bar: Bar) -> tuple[bool, bool]:
        """Return source decisions after committing the current indicator values."""
        close = bar.close.as_double()
        previous_fast = self.fast_ema
        previous_slow = self.slow_ema
        self.fast_ema = update_ema(previous_fast, close, self.config.fast_ema_period)
        self.slow_ema = update_ema(previous_slow, close, self.config.slow_ema_period)
        self.rsi.update_raw(close)
        if not self.rsi.initialized:
            return False, False
        return crossover_signals(
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            fast=self.fast_ema,
            slow=self.slow_ema,
            rsi=self.rsi.value * 100.0,
        )

    # ------------------------------------------------------------ order state

    def _position_sign(self) -> int:
        instrument_id = self.config.instrument_id
        if self.portfolio.is_net_long(instrument_id):
            return 1
        if self.portfolio.is_net_short(instrument_id):
            return -1
        return 0

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, position: int) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if position != 0 or self._open_positions():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False
            self.active_exit_levels = None

    def _restore_exit_levels(self) -> bool:
        """Rebuild exit levels lost on restart from the cached average entry price.

        Uses ``source_exit_levels`` with ``avg_px_open`` as the signal close (same maths as
        at entry). Returns False when this strategy has no position record or no usable
        average price, so the caller closes through the exit latch.
        """
        positions = self._open_positions()
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0 or self.instrument is None:
            return False
        self.active_exit_levels = source_exit_levels(
            signal_close=avg,
            tick_size=self.instrument.price_increment.as_double(),
            stop_loss_ticks=self.config.stop_loss_ticks,
            take_profit_ratio=self.config.take_profit_ratio,
        )
        return True

    # --------------------------------------------------------------- openings

    def _submit_entry_target(self, side: OrderSide, close: float, position: int) -> None:
        """Open, refresh, or reverse toward the source entry direction."""
        assert self.instrument is not None
        levels = source_exit_levels(
            signal_close=close,
            tick_size=self.instrument.price_increment.as_double(),
            stop_loss_ticks=self.config.stop_loss_ticks,
            take_profit_ratio=self.config.take_profit_ratio,
        )
        wanted = 1 if side == OrderSide.BUY else -1
        if position == wanted:
            self.active_exit_levels = levels
            return
        if position != 0:
            self._pending_reversal = (side, close, levels)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, levels)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, close: float, levels: tuple[float, float]) -> None:
        quantity = self._quantity(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tags=["LONG" if side == OrderSide.BUY else "SHORT"],
        )
        self._pending_exit_levels[order.client_order_id] = levels
        self.submit_order(order)

    def _quantity(self, price: float) -> Quantity | None:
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

    # ------------------------------------------------------------------ events

    def on_order_filled(self, event) -> None:
        """Activate the source exit levels after an entry fills."""
        levels = self._pending_exit_levels.pop(event.client_order_id, None)
        if levels is not None:
            self.active_exit_levels = levels

    def on_order_rejected(self, event) -> None:
        self._pending_exit_levels.pop(event.client_order_id, None)

    def on_order_canceled(self, event) -> None:
        self._pending_exit_levels.pop(event.client_order_id, None)
        self._try_pending_reversal()

    def on_position_closed(self, event) -> None:
        self.active_exit_levels = None
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.fast_ema = None
        self.slow_ema = None
        self.active_exit_levels = None
        self._pending_exit_levels.clear()
        self._pending_reversal = None
        self._exit_pending = False
