from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ha-body-momentum-ma-bracket"


class HaBodyMomentumMaBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 20
    trend_ma_length: PositiveInt = 200
    body_momentum_fast: PositiveInt = 1
    body_momentum_slow: PositiveInt = 5
    ha_candle_strength: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 6.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HaBodyMomentumMaBracket(Strategy):
    """SMA trend filter with candle-body momentum ratio and percent brackets.

    FMZ index 3219 — Mean-Reversion-Trend-Following-Strategy-Based-on-HA-Momentum-Breakout.md.
    Pine long when close > SMA20, SMA20 > SMA200, body-momentum ratio exceeds the
    strength input, and close > open; short is the mirror. ``strategy.exit`` tick
    profit/loss is mapped to percent brackets. Source ``period: 45m`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance has no 45m). Regular OHLC replaces HA bars.
    Managed ``order_fraction`` replaces Pine percent-of-equity sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source percent brackets (``stop_loss_pct`` /
    ``take_profit_pct`` from the actual average entry price, checked on bar close) are
    kept and now latch: cancel open orders and keep closing reduce-only until flat with
    nothing pending. A net position without a position record is closed the same way.
    An opposite signal closes first and opens only after ``on_position_closed`` proves
    the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch.
    """

    def __init__(self, config: HaBodyMomentumMaBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_ma_length))
        self._trend = SimpleMovingAverage(int(config.trend_ma_length))
        slow_len = int(config.body_momentum_slow)
        self._body_ranges: deque[float] = deque(maxlen=slow_len)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        flags = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(close, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if flags is None or self._has_pending():
            return

        long_sig, short_sig = flags
        if long_sig:
            if is_long:
                return
            if is_short:
                self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_short:
                return
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._enter(OrderSide.SELL, close)

    def _bracket_hit(self, close: float, *, is_long: bool) -> bool:
        """Source percent brackets from the cached average fill (survive a restart)."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if is_long:
            self._stop_price = entry * (1.0 - sl / 100.0)
            self._take_profit_price = entry * (1.0 + tp / 100.0)
            return close * 100.0 <= entry * (100.0 - sl) or close * 100.0 >= entry * (100.0 + tp)
        self._stop_price = entry * (1.0 + sl / 100.0)
        self._take_profit_price = entry * (1.0 - tp / 100.0)
        return close * 100.0 >= entry * (100.0 + sl) or close * 100.0 <= entry * (100.0 - tp)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        body = abs(open_px - close)
        self._body_ranges.append(body)
        self._fast.update_raw(close)
        self._trend.update_raw(close)
        if (
            not self._fast.initialized
            or not self._trend.initialized
            or len(self._body_ranges) < self._body_ranges.maxlen
        ):
            return None
        fast = float(self._fast.value)
        trend = float(self._trend.value)
        slow_avg = sum(self._body_ranges) / len(self._body_ranges)
        momentum = body / slow_avg if slow_avg > 0.0 else 0.0
        strong = momentum > float(self.config.ha_candle_strength)
        long_sig = close > fast and fast > trend and strong and close > open_px
        short_sig = close < fast and fast < trend and strong and close < open_px
        return long_sig, short_sig

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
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
        self._fast.reset()
        self._trend.reset()
        self._body_ranges.clear()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
