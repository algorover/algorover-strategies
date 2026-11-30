from __future__ import annotations

from collections import deque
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fib-midline-cross-limit-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FibMidlineCrossLimitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    range_length: PositiveInt = 100
    fib_level: PositiveFloat = 0.5
    exit_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60


class FibMidlineCrossLimitFlip(Strategy):
    """Fibonacci midline cross entries with rolling high/low limit exits.

    FMZ index 4625 (指数均线交叉策略Exponential-Moving-Average-Crossover-Strategy.md).
    Title mentions EMA crossover but executable Pine is ``Fibonacci Strategy``: midline
    ``lowest(low,100) + range * fib_level``; long on ``crossover(close, fib_price)``,
    short on crossunder; limit exits at ``highest(high,10)`` / ``lowest(low,10)``;
    flags reset on cross through exit levels. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Review 2026-08-19: limit exit price is fixed at
    entry bar (Pine ``strategy.exit`` once per crossover), not rolling.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders. The
    source has no loss exit, so an added ``stop_loss_pct`` stop from the actual
    average fill is checked on completed bars. A stop or limit-exit hit cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FibMidlineCrossLimitFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct <= 50.0:
            raise ValueError("stop_loss_pct must be in [0.1, 50]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = max(int(config.range_length), int(config.exit_length)) + 2
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._prev_close: float | None = None
        self._prev_fib: float | None = None
        self._prev_long_exit: float | None = None
        self._prev_short_exit: float | None = None
        self._in_long = False
        self._in_short = False
        self._active_long_exit = None
        self._active_short_exit = None
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        state = self._advance(bar, trade=True)
        reset_flags = state is not None and state[4]

        average = self._average_fill()
        unprotected = (is_long or is_short) and average <= 0.0
        stop_hit = self._stop_hit(is_long, is_short, average=average, high=high, low=low)
        limit_hit = (
            is_long and self._active_long_exit is not None and high >= self._active_long_exit
        ) or (
            is_short and self._active_short_exit is not None and low <= self._active_short_exit
        )
        if self._exit_pending or unprotected or stop_hit or limit_hit:
            if is_long:
                self._active_long_exit = None
            if is_short:
                self._active_short_exit = None
            if reset_flags:
                self._reset_flags()
            self._run_exit_latch(is_long, is_short)
            return

        if reset_flags:
            self._reset_flags()
        if state is None or self._has_pending():
            return

        long_entry, short_entry, long_exit, short_exit, _ = state
        if long_entry and self.config.allow_long and not self._in_long:
            if is_short:
                self._in_short = False
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._open(OrderSide.BUY, close)
            self._in_long = True
            self._active_long_exit = long_exit
        elif short_entry and self.config.allow_short and not self._in_short:
            if is_long:
                self._in_long = False
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._open(OrderSide.SELL, close)
            self._in_short = True
            self._active_short_exit = short_exit

    def _reset_flags(self) -> None:
        self._in_long = False
        self._in_short = False
        self._active_long_exit = None
        self._active_short_exit = None

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _stop_hit(self, is_long: bool, is_short: bool, *, average: float, high: float, low: float) -> bool:
        # Compare scaled by 100 so an exact touch of the percent stop is not missed.
        if average <= 0.0:
            return False
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= average * (100.0 - pct)
        if is_short:
            return high * 100.0 >= average * (100.0 + pct)
        return False

    def _levels(self) -> tuple[float, float, float] | None:
        rlen = int(self.config.range_length)
        elen = int(self.config.exit_length)
        if len(self._highs) < rlen or len(self._lows) < rlen:
            return None
        range_high = max(list(self._highs)[-rlen:])
        range_low = min(list(self._lows)[-rlen:])
        fib = range_low + (range_high - range_low) * float(self.config.fib_level)
        long_exit = max(list(self._highs)[-elen:])
        short_exit = min(list(self._lows)[-elen:])
        return fib, long_exit, short_exit

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_close = self._prev_close
        prior_fib = self._prev_fib
        prior_long_exit = self._prev_long_exit
        prior_short_exit = self._prev_short_exit

        self._highs.append(high)
        self._lows.append(low)
        levels = self._levels()
        self._prev_close = close

        if levels is None:
            self._prev_fib = None
            self._prev_long_exit = None
            self._prev_short_exit = None
            return None

        fib, long_exit, short_exit = levels
        self._prev_fib = fib
        self._prev_long_exit = long_exit
        self._prev_short_exit = short_exit

        if not trade or prior_close is None or prior_fib is None:
            return None

        long_entry = _crossed_over(prior_close, prior_fib, close, fib)
        short_entry = _crossed_under(prior_close, prior_fib, close, fib)
        reset_flags = False
        if prior_long_exit is not None and prior_short_exit is not None:
            reset_flags = (
                _crossed_over(prior_close, prior_long_exit, close, long_exit)
                or _crossed_under(prior_close, prior_short_exit, close, short_exit)
            )

        return long_entry, short_entry, long_exit, short_exit, reset_flags

    # ------------------------------------------------------------ order state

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

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_fib = None
        self._prev_long_exit = None
        self._prev_short_exit = None
        self._reset_flags()
        self._pending_reversal = None
        self._exit_pending = False
