from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "sma5-21-14-28-cross-flip"


class Sma5211428CrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_fast_length: PositiveInt = 5
    long_slow_length: PositiveInt = 21
    short_fast_length: PositiveInt = 14
    short_slow_length: PositiveInt = 28
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class Sma5211428CrossFlip(Strategy):
    """Independent SMA cross legs: SMA5/21 long entries and SMA14/28 short entries.

    FMZ index 5080 (Moving-Average-Crossover-Strategy.md). Executable Pine only
    issues ``strategy.entry`` on ``crossover(sma5, sma21)`` and
    ``crossunder(sma14, sma28)`` with no explicit closes. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders are sized only by the shared
    managed capital-fraction decision against the Runtime exposure snapshot. An
    opposite signal closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with nothing pending.
    The source has no loss exit, so an added ``stop_loss_pct`` stop from the
    actual average entry bounds the loss.
    A stop hit cancels open orders and latches reduce-only closes until
    actually flat with no working orders; no entry is taken on that path.
    """

    def __init__(self, config: Sma5211428CrossFlipConfig) -> None:
        super().__init__(config)
        if config.long_fast_length >= config.long_slow_length:
            raise ValueError("long_fast_length must be less than long_slow_length")
        if config.short_fast_length >= config.short_slow_length:
            raise ValueError("short_fast_length must be less than short_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._long_fast = SimpleMovingAverage(int(config.long_fast_length))
        self._long_slow = SimpleMovingAverage(int(config.long_slow_length))
        self._short_fast = SimpleMovingAverage(int(config.short_fast_length))
        self._short_slow = SimpleMovingAverage(int(config.short_slow_length))
        self._prev_long_fast: float | None = None
        self._prev_long_slow: float | None = None
        self._prev_short_fast: float | None = None
        self._prev_short_slow: float | None = None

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        long_sig, short_sig = signals if signals is not None else (False, False)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if short_sig:
            # Pine issues the long entry first and the short entry last: the short wins.
            if not is_short:
                self._flip_or_enter(OrderSide.SELL, close, opposite_open=in_position)
        elif long_sig and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=in_position)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._long_fast.update_raw(close)
        self._long_slow.update_raw(close)
        self._short_fast.update_raw(close)
        self._short_slow.update_raw(close)
        if not (
            self._long_fast.initialized
            and self._long_slow.initialized
            and self._short_fast.initialized
            and self._short_slow.initialized
        ):
            return None

        long_fast = self._long_fast.value
        long_slow = self._long_slow.value
        short_fast = self._short_fast.value
        short_slow = self._short_slow.value
        enter_long = False
        enter_short = False
        if (
            trade
            and self._prev_long_fast is not None
            and self._prev_long_slow is not None
            and self._prev_short_fast is not None
            and self._prev_short_slow is not None
        ):
            enter_long = _crossed_over(
                self._prev_long_fast,
                self._prev_long_slow,
                long_fast,
                long_slow,
            )
            enter_short = _crossed_under(
                self._prev_short_fast,
                self._prev_short_slow,
                short_fast,
                short_slow,
            )

        self._prev_long_fast = long_fast
        self._prev_long_slow = long_slow
        self._prev_short_fast = short_fast
        self._prev_short_slow = short_slow
        if not trade:
            return None
        return enter_long, enter_short

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _clear_trade(self) -> None:
        pass

    def _flip_or_enter(
        self, side: OrderSide, price: float, *, opposite_open: bool, closing: bool = False,
    ) -> None:
        if opposite_open:
            # Close the open position first (unless already closing); open only once flat.
            self._deferred_entry = (side, price)
            if not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._clear_trade()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average entry, checked on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_trade()
        self._long_fast.reset()
        self._long_slow.reset()
        self._short_fast.reset()
        self._short_slow.reset()
        self._prev_long_fast = None
        self._prev_long_slow = None
        self._prev_short_fast = None
        self._prev_short_slow = None
