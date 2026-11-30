from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-dual-moving-average-crossover"


def _crossed_over(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""
    return previous_fast <= previous_slow and fast > slow


def _crossed_under(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""
    return previous_fast >= previous_slow and fast < slow


def _utc_day(timestamp_ns: int) -> date:
    """Return the UTC calendar day represented by a nanosecond timestamp."""
    return datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=timezone.utc).date()


class EmaDualMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_length: PositiveInt = 9
    long_ma_length: PositiveInt = 21
    max_daily_loss: PositiveFloat = 125.0
    max_daily_profit: PositiveFloat = 1000.0
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.044644


class EmaDualMovingAverageCrossover(Strategy):
    """EMA crossover strategy with fixed daily equity limits.

    The strategy mirrors FMZ 453662 on daily close bars. An upward EMA cross
    enters or reverses long, and a downward cross enters or reverses short.
    Daily PnL is measured from the first observed equity value of each UTC day.

    Managed runtime contract: one netting position. The source fixed 1-unit order is
    replaced by the shared capital-fraction decision (``initial_capital x leverage x
    order_fraction``) against the Runtime exposure snapshot. A reversal closes the old
    side reduce-only first and opens the new side only once flat with no working
    orders. Daily equity is the strategy-marked value ``initial_capital`` plus
    realized PnL of closed positions plus the open position's realized/unrealized PnL
    at the bar close; the account balance is never read. Migration-added loss exit (not
    in the source): ``stop_loss_pct`` from the actual average fill, checked on completed
    bar lows (long) / highs (short) and derived from the cached position on every bar,
    so a restarted position is protected without stored state. The stop cancels open
    orders and latches reduce-only closes until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversals, strategy-marked daily equity, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaDualMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.short_ma_length >= config.long_ma_length:
            raise ValueError("short_ma_length must be less than long_ma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(config.short_ma_length)
        self._long_ema = ExponentialMovingAverage(config.long_ma_length)
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._current_day: date | None = None
        self._start_of_day_equity: float | None = None
        self._closed_pnl = 0.0
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_short = self._previous_short
        previous_long = self._previous_long
        short_value, long_value, ready = self._update_indicators(bar)
        close = bar.close.as_double()
        equity = self._equity(close)
        self._roll_daily_equity(_utc_day(bar.ts_event), equity)
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(
            instrument_id,
        )
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                return

        if (
            ready
            and previous_short is not None
            and previous_long is not None
            and not self._has_pending_orders()
        ):
            if _crossed_over(previous_short, previous_long, short_value, long_value):
                self._reverse_to(OrderSide.BUY, close)
            elif _crossed_under(previous_short, previous_long, short_value, long_value):
                self._reverse_to(OrderSide.SELL, close)

        # Pine evaluates the daily close rule after its entry conditions.
        if self._daily_limit_reached(equity):
            self._pending_entry = None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_indicators(self, bar: Bar) -> tuple[float, float, bool]:
        """Update both EMAs and return ``(short, long, initialized)``."""
        close = bar.close.as_double()
        self._short_ema.update_raw(close)
        self._long_ema.update_raw(close)
        if not (self._short_ema.initialized and self._long_ema.initialized):
            return 0.0, 0.0, False
        short_value = float(self._short_ema.value)
        long_value = float(self._long_ema.value)
        self._previous_short = short_value
        self._previous_long = long_value
        return short_value, long_value, True

    def _roll_daily_equity(self, current_day: date, equity: float) -> None:
        if self._current_day != current_day or self._start_of_day_equity is None:
            self._current_day = current_day
            self._start_of_day_equity = equity

    def _daily_limit_reached(self, equity: float) -> bool:
        if self._start_of_day_equity is None:
            return False
        daily_pnl = equity - self._start_of_day_equity
        return daily_pnl <= -self.config.max_daily_loss or daily_pnl >= self.config.max_daily_profit

    def _equity(self, close: float) -> float:
        """Return strategy-marked equity at ``close`` without reading the account balance."""
        assert self.instrument is not None
        equity = float(self.config.initial_capital) + self._closed_pnl
        multiplier = float(self.instrument.multiplier)
        for position in self._open_positions():
            realized = position.realized_pnl
            if realized is not None:
                equity += realized.as_double()
            side = 1.0 if position.is_long else -1.0
            equity += (
                side * (close - float(position.avg_px_open))
                * position.quantity.as_double() * multiplier
            )
        return equity

    # ------------------------------------------------------------ risk exits

    def on_position_closed(self, event) -> None:
        if event.realized_pnl is not None:
            self._closed_pnl += event.realized_pnl.as_double()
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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # --------------------------------------------------------------- openings

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Enter when flat; otherwise close reduce-only and open only once flat."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._pending_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending_orders():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._previous_short = None
        self._previous_long = None
        self._current_day = None
        self._start_of_day_equity = None
        self._closed_pnl = 0.0
        self._exit_pending = False
        self._pending_entry = None
