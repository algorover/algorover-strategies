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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-crossover-trailing-stop"


def crossover_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> str | None:
    """Return the direction produced by the original EMA crossover rules."""
    if previous_fast <= previous_slow and fast > slow:
        return "LONG"
    if previous_fast >= previous_slow and fast < slow:
        return "SHORT"
    return None


def update_long_highest_high(
    current_highest_high: float | None,
    bar_high: float,
) -> float:
    """Update the long position high-water mark from a completed bar."""
    if current_highest_high is None:
        return bar_high
    return max(current_highest_high, bar_high)


def long_trailing_stop_hit(
    highest_high: float,
    bar_low: float,
    trailing_stop_pct: float,
) -> bool:
    """Return whether a bar traded at or below the percentage trailing stop."""
    return bar_low <= highest_high * (1.0 - trailing_stop_pct)


class EmaCrossoverTrailingStopStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the EMA crossover strategy with a long trailing stop."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    trailing_stop_pct: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0007336


class EmaCrossoverTrailingStopStrategy(Strategy):
    """Bar-based migration of FMZ strategy 436009.

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision (``initial_capital x leverage x order_fraction``; the
    preset maps the legacy fixed 1 HYPE at the benchmark-window median close) against
    the Runtime exposure snapshot. The source reversed with one netting order of
    ``base + abs(net)``; a reversal now closes the old side reduce-only and opens the
    base size only once flat with no working orders. The long high-water trailing
    stop is kept. Migration-added loss exit (not in the source): ``stop_loss_pct``
    from the actual average fill for both sides, checked on completed bar lows (long)
    / highs (short) and derived from the cached position on every bar, so a restarted
    position is protected without stored state. The stop cancels open orders and
    latches reduce-only closes until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversals, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaCrossoverTrailingStopStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        if not 0.001 <= config.trailing_stop_pct < 1.0:
            raise ValueError("Trailing stop percentage must be at least 0.001 and less than one")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.fast = ExponentialMovingAverage(config.fast_length)
        self.slow = ExponentialMovingAverage(config.slow_length)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.tracked_position = "FLAT"
        self.highest_high: float | None = None
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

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
        close = bar.close.as_double()
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if trade:
            # A reversal that could not open before the next bar is stale.
            self._pending_entry = None
            in_position = self._position() != "FLAT"
            if self._exit_pending or (in_position and self._stop_hit(bar)):
                if self._latch_exit(in_position):
                    return
        if not self.fast.initialized or not self.slow.initialized:
            return

        fast = self.fast.value
        slow = self.slow.value
        previous_fast = self.previous_fast
        previous_slow = self.previous_slow
        self.previous_fast = fast
        self.previous_slow = slow
        if not trade or previous_fast is None or previous_slow is None:
            return

        position = self._position()
        self._update_position_state(position, bar.high.as_double())
        if self._has_pending_orders():
            return

        if (
            position == "LONG"
            and self.highest_high is not None
            and long_trailing_stop_hit(
                self.highest_high,
                bar.low.as_double(),
                self.config.trailing_stop_pct,
            )
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        signal = crossover_signal(previous_fast, previous_slow, fast, slow)
        if signal is not None and signal != position:
            side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
            if position == "FLAT":
                self._enter(side, close)
            else:
                self._reverse(side, close)

    def _update_position_state(self, position: str, bar_high: float) -> None:
        if position != self.tracked_position:
            self.highest_high = bar_high if position == "LONG" else None
            self.tracked_position = position
        elif position == "LONG":
            self.highest_high = update_long_highest_high(self.highest_high, bar_high)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    # ------------------------------------------------------------ risk exits

    def on_position_closed(self, event) -> None:
        if self._exit_pending:
            if not self._open_positions() and not self._has_pending_orders():
                self._exit_pending = False
            return
        self._try_pending_entry()

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; open only once flat with nothing pending."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending_orders():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _has_pending_orders(self) -> bool:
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
        """Size the opening order from the Runtime snapshot (never assumes flat/zero)."""
        assert self.instrument is not None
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.previous_fast = None
        self.previous_slow = None
        self.tracked_position = "FLAT"
        self.highest_high = None
        self._exit_pending = False
        self._pending_entry = None
