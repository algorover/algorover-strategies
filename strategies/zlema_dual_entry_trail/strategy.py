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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "zlema-dual-entry-trail"


class _ZeroLagEma:
    def __init__(self, length: int) -> None:
        self._ema1 = ExponentialMovingAverage(length)
        self._ema2 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._ema1.update_raw(price)
        if not self._ema1.initialized:
            return None
        self._ema2.update_raw(self._ema1.value)
        if not self._ema2.initialized:
            return None
        return self._ema1.value + (self._ema1.value - self._ema2.value)

    def reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class ZlemaDualEntryTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 34
    stop_loss_ticks: PositiveInt = 22
    take_profit_ticks: PositiveInt = 55
    use_trailing_stop: bool = True
    use_trade_session: bool = False
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class ZlemaDualEntryTrail(Strategy):
    """Dual ZLEMA cross plus price-ZLEMA cross with trailing bracket exits.

    FMZ index 3163 (Double-Moving-Average-Crossover-Trading-Strategy.md). Executable
    Pine uses LazyBear ZLEMA on ``open`` (not DEMA despite title): entries on
    ``crossover(ma00,ma01)`` or ``crossover(price,ma00)`` with alignment filter;
    closes via trailing stop from apex or fixed take-profit. Backtest args disable
    session filter. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pip distances
    mapped to instrument tick multiples.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders. A
    trailing-stop or take-profit hit cancels orders and latches reduce-only closes
    until actually flat; after a restart without trade state the stop and target
    are rebuilt from the actual average fill.
    """

    def __init__(self, config: ZlemaDualEntryTrailConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self._signal_high = 0.0
        self._signal_low = 0.0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _ZeroLagEma(int(config.fast_length))
        self._slow = _ZeroLagEma(int(config.slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_open: float | None = None
        self._entry_price = 0.0
        self._apex_high = 0.0
        self._apex_low = 0.0
        self._trail_stop = 0.0
        self._take_profit = 0.0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self.config.use_trade_session and not self._in_session(bar):
            return
        signals = self._advance(bar)
        # A staged reversal that could not open before the next bar is stale.
        self._pending_entry = None
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._signal_high = high
        self._signal_low = low
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        unprotected = not self._rebuild_trade_if_missing(is_long, is_short)
        if (
            self._exit_pending
            or unprotected
            or self._exit_hit(is_long=is_long, is_short=is_short, high=high, low=low)
        ):
            self._reset_trade()
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None or self._has_pending():
            return

        buy_sig, sell_sig = signals
        position_open = is_long or is_short
        if buy_sig and not is_long:
            self._open_or_stage(OrderSide.BUY, open_px, position_open=position_open, close_sent=False)
        elif sell_sig and not is_short:
            self._open_or_stage(OrderSide.SELL, open_px, position_open=position_open, close_sent=False)

    def _exit_hit(self, *, is_long: bool, is_short: bool, high: float, low: float) -> bool:
        """Advance the source trailing stop and report a trailing-stop or take-profit hit."""
        if is_long:
            self._apex_high = max(self._apex_high, high)
            if self.config.use_trailing_stop:
                sl_dist = self._sl_distance()
                self._trail_stop = max(self._trail_stop, self._apex_high - sl_dist)
                if low <= self._trail_stop:
                    return True
            elif self._trail_stop > 0.0 and low <= self._trail_stop:
                return True
            return self._take_profit > 0.0 and high >= self._take_profit
        if is_short:
            self._apex_low = min(self._apex_low, low) if self._apex_low > 0.0 else low
            if self.config.use_trailing_stop:
                sl_dist = self._sl_distance()
                trail = self._apex_low + sl_dist
                self._trail_stop = min(self._trail_stop, trail) if self._trail_stop > 0.0 else trail
                if high >= self._trail_stop:
                    return True
            elif self._trail_stop > 0.0 and high >= self._trail_stop:
                return True
            return self._take_profit > 0.0 and low <= self._take_profit
        return False

    def _rebuild_trade_if_missing(self, is_long: bool, is_short: bool) -> bool:
        """Rebuild stop/target state (e.g. after restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the
        caller fails closed through the exit latch.
        """
        if not (is_long or is_short) or self._entry_price > 0.0:
            return True
        average = self._average_entry()
        if average <= 0.0:
            return False
        self._set_trade(OrderSide.BUY if is_long else OrderSide.SELL, average, average, average)
        return True

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        prev_open = self._prev_open
        fast = self._fast.update(open_px)
        slow = self._slow.update(open_px)
        if fast is None or slow is None or prev_fast is None or prev_slow is None or prev_open is None:
            if fast is not None:
                self._prev_fast = fast
            if slow is not None:
                self._prev_slow = slow
            self._prev_open = open_px
            return None

        cross_lines = _crossed_over(prev_fast, prev_slow, fast, slow)
        cross_price_up = _crossed_over(prev_open, prev_fast, open_px, fast) and fast > slow
        cross_lines_dn = _crossed_under(prev_fast, prev_slow, fast, slow)
        cross_price_dn = _crossed_under(prev_open, prev_fast, open_px, fast) and fast < slow

        self._prev_fast = fast
        self._prev_slow = slow
        self._prev_open = open_px
        return cross_lines or cross_price_up, cross_lines_dn or cross_price_dn

    def _sl_distance(self) -> float:
        assert self.instrument is not None
        tick = float(self.instrument.price_increment)
        return float(self.config.stop_loss_ticks) * tick * 10.0

    def _tp_distance(self) -> float:
        assert self.instrument is not None
        tick = float(self.instrument.price_increment)
        return float(self.config.take_profit_ticks) * tick * 10.0

    def _in_session(self, bar: Bar) -> bool:
        ts = bar.ts_event
        hour = (ts // 3_600_000_000_000) % 24
        minute = (ts // 60_000_000_000) % 60
        clock = hour * 100 + minute
        return 400 <= clock < 1500

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_trade(side, price, self._signal_high, self._signal_low)

    def _set_trade(self, side: OrderSide, price: float, high: float, low: float) -> None:
        sl = self._sl_distance()
        tp = self._tp_distance()
        self._entry_price = price
        if side == OrderSide.BUY:
            self._apex_high = high
            self._trail_stop = price - sl if not self.config.use_trailing_stop else 0.0
            self._take_profit = price + tp
        else:
            self._apex_low = low
            self._trail_stop = price + sl if not self.config.use_trailing_stop else 0.0
            self._take_profit = price - tp

    def _reset_trade(self) -> None:
        self._entry_price = 0.0
        self._apex_high = 0.0
        self._apex_low = 0.0
        self._trail_stop = 0.0
        self._take_profit = 0.0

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

    def _average_entry(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_entry = None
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
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    # --------------------------------------------------------------- openings

    def _open_or_stage(
        self, side: OrderSide, price: float, *, position_open: bool, close_sent: bool,
    ) -> None:
        """Open from flat, or close reduce-only first and open only once flat."""
        if not position_open:
            self._open(side, price)
            return
        self._pending_entry = (side, price)
        if not close_sent:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        # The close may already have filled synchronously (backtest), before staging.
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_open = None
        self._reset_trade()
        self._pending_entry = None
        self._exit_pending = False
