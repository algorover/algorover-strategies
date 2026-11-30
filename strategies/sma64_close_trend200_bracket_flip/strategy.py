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


STRATEGY_SLUG = "sma64-close-trend200-bracket-flip"


class Sma64CloseTrend200BracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_length: PositiveInt = 64
    fast_length: PositiveInt = 1
    trend_length: PositiveInt = 200
    long_stop_loss_pct: PositiveFloat = 1.0
    long_take_profit_pct: PositiveFloat = 3.0
    short_stop_loss_pct: PositiveFloat = 1.0
    short_take_profit_pct: PositiveFloat = 3.0
    fill_stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma64CloseTrend200BracketFlip(Strategy):
    """SMA(64)/close cross with SMA(200) trend filter and percent brackets.

    FMZ index 5603 (Golden-Cross-Death-Cross-Moving-Average-Trading-Strategy.md).
    Executable Pine uses ``crossover(long_ma, short_ma)`` with ``long_length=64`` and
    ``short_length=1`` (SMA(1) equals close), filtered by both series relative to
    ``trend_ma=200``. Opposite crosses call ``strategy.close``; ``strategy.exit``
    refreshes 1%/3% brackets from the current close. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    2026-08-21: cross/bracket exits run before the pending-order entry gate.

    Strategy Refactor V3 (2026-09-26): opening orders are sized only by the shared
    managed capital-fraction decision against the Runtime exposure snapshot. An
    opposite signal closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with nothing pending.
    The source brackets are re-anchored at every close, so an added
    ``fill_stop_loss_pct`` stop from the actual average entry bounds the loss.
    A stop hit cancels open orders and latches reduce-only closes until
    actually flat with no working orders; no entry is taken on that path.
    """

    def __init__(self, config: Sma64CloseTrend200BracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.long_stop_loss_pct < 0.1 or config.short_stop_loss_pct < 0.1:
            raise ValueError("long/short stop_loss_pct must be >= 0.1")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._trend = SimpleMovingAverage(int(config.trend_length))
        self._prev_slow: float | None = None
        self._prev_close: float | None = None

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
        if signals is None:
            return
        # Source brackets re-anchored at the current close (not a cumulative loss bound).
        if is_long:
            sl_pct = float(self.config.long_stop_loss_pct) / 100.0
            tp_pct = float(self.config.long_take_profit_pct) / 100.0
            stop = close * (1.0 - sl_pct)
            target = close * (1.0 + tp_pct)
            if low <= stop or high >= target or signals["exit_long"]:
                self.close_all_positions(trade_id, reduce_only=True)
                return
        elif is_short:
            sl_pct = float(self.config.short_stop_loss_pct) / 100.0
            tp_pct = float(self.config.short_take_profit_pct) / 100.0
            stop = close * (1.0 + sl_pct)
            target = close * (1.0 - tp_pct)
            if high >= stop or low <= target or signals["exit_short"]:
                self.close_all_positions(trade_id, reduce_only=True)
                return
        if self._has_pending():
            return
        if signals["enter_long"] and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=in_position)
        elif signals["enter_short"] and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=in_position)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_slow = self._prev_slow
        prev_close = self._prev_close
        self._slow.update_raw(close)
        self._trend.update_raw(close)
        if not self._slow.initialized or not self._trend.initialized:
            self._prev_slow = float(self._slow.value) if self._slow.initialized else None
            self._prev_close = close
            return None

        slow_val = float(self._slow.value)
        trend_val = float(self._trend.value)
        fast_val = close

        enter_long = enter_short = exit_long = exit_short = False
        if trade and prev_slow is not None and prev_close is not None:
            cross_up = _crossed_over(prev_slow, prev_close, slow_val, fast_val)
            cross_dn = _crossed_under(prev_slow, prev_close, slow_val, fast_val)
            enter_long = cross_up and slow_val > trend_val and fast_val > trend_val
            enter_short = cross_dn and slow_val < trend_val and fast_val < trend_val
            exit_long = cross_dn
            exit_short = cross_up

        self._prev_slow = slow_val
        self._prev_close = close
        if not trade:
            return None
        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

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
        pct = float(self.config.fill_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._slow.reset()
        self._trend.reset()
        self._prev_slow = None
        self._prev_close = None
