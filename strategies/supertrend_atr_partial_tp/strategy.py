from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineSupertrend:
    """Pine v5 ``ta.supertrend(factor, atrPeriod)`` line."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close

        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.supertrend = lower_band if direction == -1 else upper_band
        return self.supertrend

    def reset(self) -> None:
        self.__init__(self.atr_period, self.factor)


STRATEGY_SLUG = "supertrend-atr-partial-tp"


class SupertrendAtrPartialTpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    supertrend_atr_period: PositiveInt = 9
    supertrend_factor: PositiveFloat = 2.5
    atr_stop_period: PositiveInt = 14
    atr_stop_multiplier: PositiveFloat = 1.5
    risk_reward_breakeven: PositiveFloat = 0.75
    risk_reward_take_profit: PositiveFloat = 0.75
    first_take_profit_fraction: PositiveFloat = 0.50
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendAtrPartialTp(Strategy):
    """SuperTrend signal with ATR stop, partial TP, and breakeven trail.

    FMZ index 3611 (SuperTrend-Quantitative-Trading-Strategy-for-Bitcoin.md). Entries
    on ``ta.supertrend`` crossovers; separate ATR(14)×1.5 stop; 50% partial at 0.75 RR;
    stop moves to entry after breakeven touch; opposite SuperTrend cross closes.
    Pine equity-scaled sizing replaced by managed ``order_fraction``. Source ``period: 1h``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The recorded ATR stop cancels open orders and closes
    reduce-only through a latch that holds until flat with nothing pending; an open
    position without recorded stop state (e.g. after a restart) is closed through the
    same latch. The partial take profit is a reduce-only order sized from the actual
    position. An opposite cross closes reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop exit latch with
    restart protection, close-then-open flip.
    """

    def __init__(self, config: SupertrendAtrPartialTpConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0 < config.first_take_profit_fraction <= 1.0:
            raise ValueError("first_take_profit_fraction must be in (0, 1]")
        if config.atr_stop_multiplier < 0.1:
            raise ValueError("atr_stop_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._supertrend = _PineSupertrend(
            int(config.supertrend_atr_period),
            float(config.supertrend_factor),
        )
        self._atr_stop = AverageTrueRange(
            int(config.atr_stop_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._prev_close: float | None = None
        self._prev_line: float | None = None
        self._stop_price: float | None = None
        self._take_profit: float | None = None
        self._breakeven: float | None = None
        self._partial_done = False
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        stop_hit = in_position and (
            self._stop_price is None
            or self._entry_price() is None
            or self._manage_open(high, low, is_long)
        )
        if self._exit_pending or stop_hit:
            self._reset_trade_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return

        buy, sell = signals
        if (is_long and sell) or (is_short and buy):
            # Close the opposite position first; open only once actually flat.
            self._reset_trade_state()
            self._deferred_entry = (OrderSide.SELL if sell else OrderSide.BUY, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if in_position:
            return
        if buy:
            self._open_long(close)
        elif sell:
            self._open_short(close)

    def _enter(self, side: OrderSide, price: float) -> None:
        if side == OrderSide.BUY:
            self._open_long(price)
        else:
            self._open_short(price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr_stop.update_raw(high, low, close)
        line = self._supertrend.update(high, low, close)
        if line is None or self._prev_close is None or self._prev_line is None:
            if line is not None:
                self._prev_line = line
            self._prev_close = close
            return None

        buy = crossed_over(self._prev_close, self._prev_line, close, line)
        sell = crossed_under(self._prev_close, self._prev_line, close, line)
        self._prev_close = close
        self._prev_line = line
        if not trade:
            return None
        return buy, sell

    def _open_long(self, close: float) -> None:
        if not self._atr_stop.initialized:
            return
        long_stop = close - float(self._atr_stop.value) * self.config.atr_stop_multiplier
        distance = close - long_stop
        self._stop_price = long_stop
        self._breakeven = close + distance * self.config.risk_reward_breakeven
        self._take_profit = close + distance * self.config.risk_reward_take_profit
        self._partial_done = False
        quantity = self._qty(close)
        if quantity is None:
            self._reset_trade_state()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _open_short(self, close: float) -> None:
        if not self._atr_stop.initialized:
            return
        short_stop = close + float(self._atr_stop.value) * self.config.atr_stop_multiplier
        distance = short_stop - close
        self._stop_price = short_stop
        self._breakeven = close - distance * self.config.risk_reward_breakeven
        self._take_profit = close - distance * self.config.risk_reward_take_profit
        self._partial_done = False
        quantity = self._qty(close)
        if quantity is None:
            self._reset_trade_state()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _manage_open(self, high: float, low: float, is_long: bool) -> bool:
        """Advance breakeven/partial state; return True when the recorded stop is hit."""
        if self._stop_price is None:
            return True

        if is_long and self._breakeven is not None and high > self._breakeven:
            entry = self._entry_price()
            if entry is not None:
                self._stop_price = entry
            self._breakeven = None

        if not is_long and self._breakeven is not None and low < self._breakeven:
            entry = self._entry_price()
            if entry is not None:
                self._stop_price = entry
            self._breakeven = None

        stop_hit = (is_long and low <= self._stop_price) or (not is_long and high >= self._stop_price)
        if (
            not stop_hit
            and not self._partial_done
            and self._take_profit is not None
            and ((is_long and high >= self._take_profit) or (not is_long and low <= self._take_profit))
        ):
            self._partial_close(is_long)
            self._partial_done = True
        return stop_hit

    def _partial_close(self, is_long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        raw = float(position.quantity) * self.config.first_take_profit_fraction
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)  # type: ignore[union-attr]
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_trade_state(self) -> None:
        self._stop_price = None
        self._take_profit = None
        self._breakeven = None
        self._partial_done = False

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend.reset()
        self._atr_stop.reset()
        self._prev_close = self._prev_line = None
        self._reset_trade_state()
