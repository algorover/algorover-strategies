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
from nautilus_trader.model.enums import OrderSide, PositionSide
from nautilus_trader.model.events import PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fib-swing-retrace-cross-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FibSwingRetraceCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 20
    fib_low_ratio: PositiveFloat = 0.382
    fib_high_ratio: PositiveFloat = 0.618
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class FibSwingRetraceCrossBracket(Strategy):
    """Swing-range Fibonacci retracement cross with percent brackets.

    FMZ index 5204 (Automated-Fibonacci-Retracement-Trading-System-Strategy.md).
    ``highest(high, lookback)`` / ``lowest(low, lookback)`` anchor 38.2% and
    61.8% levels; long on ``crossover(close, fib618)``, short on
    ``crossunder(close, fib382)`` with 1%/2% stop/limit brackets. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine equity-risk sizing maps to
    the managed ``order_fraction``.
    Changelog 2026-08-20 review: same-bar long+short signals prefer short like Pine.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A flip
    closes reduce-only first and opens only once flat with no working orders.
    Resting reduce-only stop/limit brackets come from the actual average fill;
    if they are missing while a position is open (e.g. after a restart) they are
    rebuilt from ``avg_px_open``. A completed bar through the stop level (or a
    net position without a strategy position record) cancels orders and latches
    reduce-only closes until actually flat with nothing pending.
    """

    def __init__(self, config: FibSwingRetraceCrossBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.lookback)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._prev_close: float | None = None
        self._prev_fib382: float | None = None
        self._prev_fib618: float | None = None
        self._pending_flip_side: OrderSide | None = None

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
        signals = self._advance(bar, trade=True)
        if self._guard_position(bar):
            return
        if signals is None or self._has_entry_pending():
            return
        long_sig, short_sig = signals
        if not long_sig and not short_sig:
            return
        # Pine runs the short ``if`` after long; when both fire, short wins.
        desired = OrderSide.SELL if short_sig else OrderSide.BUY
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (desired == OrderSide.BUY and is_long) or (desired == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._pending_flip_side = desired
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(desired, bar.close.as_double())

    def _guard_position(self, bar: Bar) -> bool:
        """Latch on a stop breach, rebuild missing brackets; True blocks entries."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        ):
            self._run_exit_latch(in_position)
            return True
        if in_position and not self._protection_orders():
            positions = self._open_positions()
            entry = max((float(p.avg_px_open) for p in positions), default=0.0)
            quantity = positions[0].quantity if positions else None
            if entry > 0.0 and quantity is not None:
                self._submit_protection(entry, quantity, is_long=is_long)
        return False

    def _protection_orders(self) -> list:
        orders = list(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        ) + list(
            self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )
        return [order for order in orders if order.is_reduce_only]

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Bar-close backstop for the resting stop; fail closed without a position record."""
        entry = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_flip_side = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _fib_levels(self) -> tuple[float, float] | None:
        if len(self._highs) < int(self.config.lookback) or len(self._lows) < int(self.config.lookback):
            return None
        swing_high = max(self._highs)
        swing_low = min(self._lows)
        span = swing_high - swing_low
        fib382 = swing_low + span * float(self.config.fib_low_ratio)
        fib618 = swing_low + span * float(self.config.fib_high_ratio)
        return fib382, fib618

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        close = bar.close.as_double()
        levels = self._fib_levels()
        long_sig = short_sig = False
        if trade and levels is not None:
            fib382, fib618 = levels
            prev_close = self._prev_close
            prev382 = self._prev_fib382
            prev618 = self._prev_fib618
            if prev_close is not None and prev618 is not None:
                long_sig = _crossed_over(prev_close, prev618, close, fib618)
            if prev_close is not None and prev382 is not None:
                short_sig = _crossed_under(prev_close, prev382, close, fib382)
        if levels is not None:
            self._prev_fib382, self._prev_fib618 = levels
        self._prev_close = close
        if not trade or levels is None:
            return None
        return long_sig, short_sig

    def _has_entry_pending(self) -> bool:
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) + self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(not order.is_reduce_only for order in orders)

    def _submit_entry(self, side: OrderSide, price: float | None = None) -> None:
        assert self.instrument is not None
        if price is None:
            bars = self.cache.bars(self.signal_bar_type)
            if not bars:
                return
            price = bars[-1].close.as_double()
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

    def _protection_prices(self, entry_price: float, *, is_long: bool) -> tuple[float, float]:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if is_long:
            return entry_price * (1.0 - sl / 100.0), entry_price * (1.0 + tp / 100.0)
        return entry_price * (1.0 + sl / 100.0), entry_price * (1.0 - tp / 100.0)

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        is_long = event.side == PositionSide.LONG
        self._submit_protection(float(event.avg_px_open), event.quantity, is_long=is_long)

    def _submit_protection(self, entry: float, quantity, *, is_long: bool) -> None:
        """Resting reduce-only stop and limit sized from the actual position."""
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        stop_px, limit_px = self._protection_prices(entry, is_long=is_long)
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(stop_px),
                reduce_only=True,
                tags=["STOP_LOSS"],
            ),
        )
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                price=self.instrument.make_price(limit_px),
                reduce_only=True,
                post_only=False,
                tags=["TAKE_PROFIT"],
            ),
        )

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_flip()

    def on_order_canceled(self, event) -> None:
        self._try_pending_flip()

    def _try_pending_flip(self) -> None:
        """Open the pending flip only once flat with no working orders."""
        desired = self._pending_flip_side
        if desired is None or self._exit_pending or self.instrument is None:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_flip_side = None
        bars = self.cache.bars(self.signal_bar_type)
        if bars:
            self._submit_entry(desired, bars[-1].close.as_double())

    def on_stop(self) -> None:
        self._pending_flip_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_fib382 = None
        self._prev_fib618 = None
        self._pending_flip_side = None
        self._exit_pending = False
