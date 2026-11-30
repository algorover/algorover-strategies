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


STRATEGY_SLUG = "double-bottom-sr-fib-flip"


class DoubleBottomSrFibFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 21
    swing_low_threshold: PositiveFloat = 1.5
    fib_level_1: PositiveFloat = 0.618
    fib_level_3: PositiveFloat = 1.618
    sr_period: PositiveInt = 21
    sr_threshold: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DoubleBottomSrFibFlip(Strategy):
    """Double-bottom Adam/Eve pattern with Fibonacci and S/R level flip.

    FMZ index 4227 (Multi-Pattern-Recognition-and-SR-Level-Trading-Strategy.md).
    Long when S/R level exceeds 1.618 fib extension; short when S/R below 0.618 fib.
    Swing-low pattern detection with sharpness filter. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (``order_fraction`` replaces the old balance-based
    ``notional_fraction``). An opposite signal closes the open position reduce-only
    first and defers the new side until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DoubleBottomSrFibFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.lookback_period)
        self._lows: deque[float] = deque(maxlen=lb * 2 + 1)
        self._highs: deque[float] = deque(maxlen=lb + 2)
        self._opens: deque[float] = deque(maxlen=lb * 2 + 1)
        self._closes: deque[float] = deque(maxlen=lb * 2 + 1)
        self._bar_index = 0
        self._first_bottom: float | None = None
        self._second_bottom: float | None = None
        self._level_1: float | None = None
        self._level_3: float | None = None
        self._sr_level = 0.0
        self._sr_bar_highs: deque[float] = deque(maxlen=int(config.sr_period))
        self._sr_bar_lows: deque[float] = deque(maxlen=int(config.sr_period))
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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._risk_guard(bar.high.as_double(), bar.low.as_double()):
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_sig and not is_long:
            self._open_when_flat(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._open_when_flat(OrderSide.SELL, close)

    def _is_swing_low(self) -> bool:
        lb = int(self.config.lookback_period)
        if len(self._lows) < lb * 2 + 1:
            return False
        lows = list(self._lows)
        center = lows[lb]
        for i in range(lb * 2 + 1):
            if lows[i] < center:
                return False
        return True

    def _sharpness(self, index: int) -> float:
        lows = list(self._lows)
        opens = list(self._opens)
        closes = list(self._closes)
        highs = list(self._highs)
        if index >= len(lows):
            return 0.0
        price_range = highs[index] - lows[index]
        body = abs(closes[index] - opens[index])
        return price_range / body if body > 0.0 else price_range

    def _update_sr(self, high: float, low: float) -> None:
        sr_period = int(self.config.sr_period)
        threshold = int(self.config.sr_threshold)
        self._sr_bar_highs.append(high)
        self._sr_bar_lows.append(low)
        if self._bar_index % sr_period != 0 or len(self._sr_bar_highs) < sr_period:
            return
        highs = list(self._sr_bar_highs)
        lows = list(self._sr_bar_lows)
        high_count = sum(1 for h in highs if abs(h - high) < high * 0.001)
        low_count = sum(1 for l in lows if abs(l - low) < low * 0.001)
        if high_count >= threshold:
            self._sr_level = high
        if low_count >= threshold:
            self._sr_level = low

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._opens.append(open_)
        self._closes.append(close)
        self._bar_index += 1
        self._update_sr(high, low)

        bottom = self._is_swing_low()
        if bottom:
            sharpness = self._sharpness(int(self.config.lookback_period))
            if self._first_bottom is None:
                self._first_bottom = low
            elif (
                self._second_bottom is None
                and low <= self._first_bottom * 1.02
                and low >= self._first_bottom * 0.98
            ):
                self._second_bottom = low

        lb = int(self.config.lookback_period)
        if self._second_bottom is not None and len(self._highs) >= lb:
            highs = list(self._highs)
            high_point = max(highs[-lb:])
            fib_base = min(self._first_bottom or low, self._second_bottom)
            fib_dist = high_point - fib_base
            self._level_1 = fib_base + fib_dist * float(self.config.fib_level_1)
            self._level_3 = fib_base + fib_dist * float(self.config.fib_level_3)

        if len(self._highs) >= 2:
            prev_highs = list(self._highs)
            if high > max(prev_highs[:-1]):
                self._first_bottom = None
                self._second_bottom = None
                self._level_1 = None
                self._level_3 = None

        long_sig = short_sig = False
        if trade and self._level_1 is not None and self._level_3 is not None and self._sr_level > 0.0:
            long_sig = self._sr_level > self._level_3
            short_sig = self._sr_level < self._level_1
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _risk_guard(self, high: float, low: float) -> bool:
        """Apply the loss exit and exit latch; True while an exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open_when_flat(self, side: OrderSide, price: float) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, price)
            return
        self._deferred_entry = (side, price)
        if not self._has_pending():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._lows.clear()
        self._highs.clear()
        self._opens.clear()
        self._closes.clear()
        self._bar_index = 0
        self._first_bottom = None
        self._second_bottom = None
        self._level_1 = None
        self._level_3 = None
        self._sr_level = 0.0
        self._sr_bar_highs.clear()
        self._sr_bar_lows.clear()
        self._exit_pending = False
        self._deferred_entry = None
