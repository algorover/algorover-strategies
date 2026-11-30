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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "double-channel-breakthrough-turtle"


class DoubleChannelBreakthroughTurtleConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enable_long: bool = True
    enable_short: bool = True
    risk_pct: PositiveFloat = 2.0
    fast_period: PositiveInt = 20
    slow_period: PositiveInt = 50
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96


class DoubleChannelBreakthroughTurtle(Strategy):
    """Trade slow-channel breakouts and exit at the fast-channel midpoint.

    FMZ strategy 437799 uses one-hour bars. While flat, the Pine strategy keeps
    a long stop at the slow-channel high and a short stop at its low. This port
    detects those stop crossings against the channel completed on the previous
    bar. If both levels are crossed in one bar, it follows TradingView's assumed
    path by selecting the level closest to the bar open.

    Position size keeps the source risk-distance formula (``risk_pct`` divided by the
    percent distance from the breakout level to the fast midpoint, as a fraction of
    capital) but only as a bounded ``strategy_size_multiplier`` in (0, 1] on top of
    the managed ``order_fraction`` budget: wide stops shrink the order, tight stops can
    no longer lever it past ``initial_capital x leverage x order_fraction``. Every
    opening goes through the shared capital-fraction decision with the Runtime exposure
    snapshot and only while flat with no pending orders; there is no pyramiding. The
    source fast-midpoint exit is the loss exit and now latches (cancel open orders,
    keep closing reduce-only) until the position is actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing with bounded risk
    multiplier (the source was uncapped), fast-midpoint exit latch.
    """

    def __init__(self, config: DoubleChannelBreakthroughTurtleConfig) -> None:
        super().__init__(config)
        if config.risk_pct > 99.0:
            raise ValueError("risk_pct must be <= 99")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.fast_period), int(config.slow_period))
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._last_close: float | None = None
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
        signal = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if signal is None:
            return
        direction, fast_midpoint, slow_high, slow_low, sizing_close = signal
        high = bar.high.as_double()
        low = bar.low.as_double()

        if (is_long and low <= fast_midpoint) or (is_short and high >= fast_midpoint):
            self._latch_exit(True)
            return
        if is_long or is_short or self._has_pending():
            return
        if direction > 0:
            self._enter(OrderSide.BUY, sizing_close, slow_high, fast_midpoint)
        elif direction < 0:
            self._enter(OrderSide.SELL, sizing_close, slow_low, fast_midpoint)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[int, float, float, float, float] | None:
        fast = int(self.config.fast_period)
        slow = int(self.config.slow_period)
        ready = len(self._highs) >= max(fast, slow)
        if ready:
            highs = list(self._highs)
            lows = list(self._lows)
            fast_high = max(highs[-fast:])
            fast_low = min(lows[-fast:])
            slow_high = max(highs[-slow:])
            slow_low = min(lows[-slow:])
            fast_midpoint = (fast_high + fast_low) / 2.0
            direction = self._breakout_direction(
                bar.open.as_double(),
                bar.high.as_double(),
                bar.low.as_double(),
                slow_high,
                slow_low,
                enable_long=self.config.enable_long,
                enable_short=self.config.enable_short,
            )
            assert self._last_close is not None
            result = (
                direction if trade else 0,
                fast_midpoint,
                slow_high,
                slow_low,
                self._last_close,
            )
        else:
            result = None
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._last_close = bar.close.as_double()
        return result

    @staticmethod
    def _breakout_direction(
        open_price: float,
        high: float,
        low: float,
        upper: float,
        lower: float,
        *,
        enable_long: bool,
        enable_short: bool,
    ) -> int:
        long_hit = enable_long and high >= upper
        short_hit = enable_short and low <= lower
        if long_hit and short_hit:
            return 1 if abs(open_price - upper) <= abs(open_price - lower) else -1
        if long_hit:
            return 1
        if short_hit:
            return -1
        return 0

    @staticmethod
    def _risk_coefficient(entry_level: float, stop_level: float, risk_pct: float) -> float | None:
        if entry_level <= 0.0:
            return None
        distance_pct = abs((stop_level / entry_level) - 1.0) * 100.0
        if distance_pct <= 0.0:
            return None
        return risk_pct / distance_pct

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _size_multiplier(self, entry_level: float, stop_level: float) -> float | None:
        """Map the source risk-distance fraction to a multiplier bounded by 1."""
        coefficient = self._risk_coefficient(entry_level, stop_level, float(self.config.risk_pct))
        if coefficient is None:
            return None
        budget = float(self.config.leverage) * float(self.config.order_fraction)
        return min(1.0, coefficient / budget)

    def _enter(
        self,
        side: OrderSide,
        close_price: float,
        entry_level: float,
        stop_level: float,
    ) -> None:
        multiplier = self._size_multiplier(entry_level, stop_level)
        if multiplier is None or close_price <= 0.0:
            return
        quantity = self._quantity(close_price, multiplier)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float, size_multiplier: float = 1.0):
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._last_close = None
        self._exit_pending = False
