from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "dual-ema-interval-opposite-flip"


class DualEmaIntervalOppositeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_interval_minutes: PositiveInt = 30
    opposite_trade_delay_minutes: PositiveInt = 1
    start_hour: int = 10
    start_minute: int = 30
    stop_hour: int = 15
    stop_minute: int = 0
    main_ema_short_period: PositiveInt = 5
    main_ema_long_period: PositiveInt = 40
    opposite_ema_short_period: PositiveInt = 5
    opposite_ema_long_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class DualEmaIntervalOppositeFlip(Strategy):
    """Fixed-interval EMA stance main trades with one opposite hedge leg.

    FMZ index 5224 (自适应双向EMA趋势交易系统与反向交易优化策略-Adaptive-Dual-Direction-EMA-Trend-Trading-System-with-Reverse-Trade-Optimization-Strategy.md).
    Main entries every ``trade_interval_minutes`` when ``ema_short > ema_long`` (long) or
    ``<`` (short) inside the daily session window. After each main trade, one opposite
    entry fires on opposite EMA cross or when ``interval - delay`` minutes elapse.
    Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``. Session hours use UTC bar time.
    Managed ``order_fraction`` replaces Pine default sizing.

    The net account holds one position. Opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. A main or
    opposite flip against an open position closes it reduce-only first and defers the
    new entry until ``on_position_closed`` proves the account flat with no pending
    orders; a flip requested while an order is pending or an entry is already deferred
    on the same bar submits nothing (the opposite leg is still marked executed, as in
    the source). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flips,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualEmaIntervalOppositeFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not (0 <= config.start_hour <= 23 and 0 <= config.stop_hour <= 23):
            raise ValueError("start_hour and stop_hour must be within 0..23")
        if not (0 <= config.start_minute <= 59 and 0 <= config.stop_minute <= 59):
            raise ValueError("start_minute and stop_minute must be within 0..59")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._main_short = ExponentialMovingAverage(int(config.main_ema_short_period))
        self._main_long = ExponentialMovingAverage(int(config.main_ema_long_period))
        self._opp_short = ExponentialMovingAverage(int(config.opposite_ema_short_period))
        self._opp_long = ExponentialMovingAverage(int(config.opposite_ema_long_period))
        self._prev_opp_short: float | None = None
        self._prev_opp_long: float | None = None
        self._last_trade_ns: int | None = None
        self._last_main_long: bool | None = None
        self._opposite_executed = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if state is None or self._has_pending():
            return
        if not self._in_trading_window(bar.ts_event):
            return

        interval_ns = int(self.config.trade_interval_minutes) * 60 * 1_000_000_000
        delay_ns = int(self.config.opposite_trade_delay_minutes) * 60 * 1_000_000_000
        time_passed = self._last_trade_ns is None or (bar.ts_event - self._last_trade_ns) >= interval_ns

        if time_passed:
            if state["main_short"] > state["main_long"]:
                self._main_entry(OrderSide.BUY, bar, long_main=True)
            elif state["main_short"] < state["main_long"]:
                self._main_entry(OrderSide.SELL, bar, long_main=False)

        if (
            not self._opposite_executed
            and self._last_trade_ns is not None
            and self._last_main_long is not None
        ):
            elapsed = bar.ts_event - self._last_trade_ns
            opp_due = elapsed >= (interval_ns - delay_ns)
            bull = _crossed_over(
                state["prev_opp_short"],
                state["prev_opp_long"],
                state["opp_short"],
                state["opp_long"],
            )
            bear = _crossed_under(
                state["prev_opp_short"],
                state["prev_opp_long"],
                state["opp_short"],
                state["opp_long"],
            )
            if opp_due or bull or bear:
                side = OrderSide.SELL if self._last_main_long else OrderSide.BUY
                self._flip(side, bar.close.as_double())
                self._opposite_executed = True

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev_opp_short = self._prev_opp_short
        prev_opp_long = self._prev_opp_long
        self._main_short.update_raw(close)
        self._main_long.update_raw(close)
        self._opp_short.update_raw(close)
        self._opp_long.update_raw(close)
        if not all(
            x.initialized
            for x in (self._main_short, self._main_long, self._opp_short, self._opp_long)
        ):
            return None
        opp_short = float(self._opp_short.value)
        opp_long = float(self._opp_long.value)
        if prev_opp_short is None or prev_opp_long is None:
            self._prev_opp_short = opp_short
            self._prev_opp_long = opp_long
            return None
        state = {
            "main_short": float(self._main_short.value),
            "main_long": float(self._main_long.value),
            "opp_short": opp_short,
            "opp_long": opp_long,
            "prev_opp_short": prev_opp_short,
            "prev_opp_long": prev_opp_long,
        }
        self._prev_opp_short = opp_short
        self._prev_opp_long = opp_long
        if not trade:
            return None
        return state

    def _in_trading_window(self, ts_event: int) -> bool:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        start = dt.replace(
            hour=int(self.config.start_hour),
            minute=int(self.config.start_minute),
            second=0,
            microsecond=0,
        )
        stop = dt.replace(
            hour=int(self.config.stop_hour),
            minute=int(self.config.stop_minute),
            second=0,
            microsecond=0,
        )
        return start <= dt <= stop

    def _main_entry(self, side: OrderSide, bar: Bar, *, long_main: bool) -> None:
        self._flip(side, bar.close.as_double())
        self._last_trade_ns = bar.ts_event
        self._last_main_long = long_main
        self._opposite_executed = False

    def _flip(self, side: OrderSide, price: float) -> None:
        if self._deferred_entry is not None or self._has_pending():
            # An opening or closing order from this bar is still in flight; never stack a second.
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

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
        self._main_short.reset()
        self._main_long.reset()
        self._opp_short.reset()
        self._opp_long.reset()
        self._prev_opp_short = None
        self._prev_opp_long = None
        self._last_trade_ns = None
        self._last_main_long = None
        self._opposite_executed = False
        self._exit_pending = False
        self._deferred_entry = None
