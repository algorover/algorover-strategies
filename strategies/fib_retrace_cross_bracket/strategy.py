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

STRATEGY_SLUG = "fib-retrace-cross-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FibRetraceCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 20
    take_profit_pct: PositiveFloat = 0.11
    stop_loss_pct: PositiveFloat = 0.055
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class FibRetraceCrossBracket(Strategy):
    """Fibonacci retracement cross entries with percent brackets.

    FMZ index 3444 (Adaptive-Trend-Following-Strategy-Based-on-Fibonacci-Retracement.md).
    Pine uses ``ta.highest(close, 20)`` / ``ta.lowest(close, 20)`` for range; long on
    ``crossover(close, fib618)``, short on ``crossunder(close, fib382)``. Brackets
    re-anchor to average entry each bar (Pine ``strategy.exit``). Absolute
    ``target_points=100`` / ``stop_loss_points=50`` converted to ``_pct`` (~0.11% /
    0.055% at BTC scale). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-14: initial port; same-bar independent long/short ``if`` flips.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders. The
    percent brackets are derived from the actual average fill on every bar, so
    they also hold after a restart; a hit cancels orders and latches reduce-only
    closes until actually flat.
    """

    def __init__(self, config: FibRetraceCrossBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.lookback)
        self._closes: deque[float] = deque(maxlen=length)
        self._prev_close: float | None = None
        self._prev_fib618: float | None = None
        self._prev_fib382: float | None = None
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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if not self._has_pending():
                self._advance(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return
        result = self._advance(bar, trade=True)
        close = bar.close.as_double()
        entry = self._average_fill()
        unprotected = (is_long or is_short) and entry <= 0.0
        if unprotected or self._brackets_hit(close, entry=entry, long=is_long, short=is_short):
            self._run_exit_latch(is_long, is_short)
            return
        if result is None:
            return
        long_sig, short_sig = result
        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _brackets_hit(self, close: float, *, entry: float, long: bool, short: bool) -> bool:
        """Percent brackets anchored to the actual average entry (Pine ``strategy.exit``).

        Compared scaled by 100 so an exact touch of a level is not missed.
        """
        if entry <= 0.0:
            return False
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if long:
            return close * 100.0 >= entry * (100.0 + tp) or close * 100.0 <= entry * (100.0 - sl)
        if short:
            return close * 100.0 <= entry * (100.0 - tp) or close * 100.0 >= entry * (100.0 + sl)
        return False

    def _fib_levels(self) -> tuple[float, float] | None:
        if len(self._closes) < int(self.config.lookback):
            return None
        high_price = max(self._closes)
        low_price = min(self._closes)
        span = high_price - low_price
        fib618 = high_price - span * 0.618
        fib382 = high_price - span * 0.382
        return fib618, fib382

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prior_close = self._prev_close
        prior618 = self._prev_fib618
        prior382 = self._prev_fib382
        self._closes.append(close)
        levels = self._fib_levels()
        self._prev_close = close
        if levels is None:
            self._prev_fib618 = None
            self._prev_fib382 = None
            return None
        fib618, fib382 = levels
        self._prev_fib618 = fib618
        self._prev_fib382 = fib382
        if not trade or prior_close is None or prior618 is None or prior382 is None:
            return None
        long_sig = _crossed_over(prior_close, prior618, close, fib618)
        short_sig = _crossed_under(prior_close, prior382, close, fib382)
        return long_sig, short_sig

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
        self._closes.clear()
        self._prev_close = None
        self._prev_fib618 = None
        self._prev_fib382 = None
        self._pending_reversal = None
        self._exit_pending = False
