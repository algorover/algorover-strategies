from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "dynamic-trend-breakthrough-exponential-moving-average-crossover-strategy"


class DynamicTrendBreakthroughEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 33
    swing_high_length: PositiveInt = 14
    swing_low_length: PositiveInt = 14
    warmup_days: PositiveInt = 33
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class DynamicTrendBreakthroughEmaCrossover(Strategy):
    """Trade the FMZ EMA crossover with rolling-high/low price brackets.

    A close crossing above EMA enters long. Any close below EMA enters or keeps
    the strategy short. Bracket prices use rolling ranges including the signal
    bar, matching Pine Script's ``ta.highest`` and ``ta.lowest`` evaluation.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with no pending orders. A bracket
    stop/take-profit breach latches an exit (cancel open orders, keep closing reduce-only)
    until flat with nothing pending. Brackets are evaluated per position side.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, side-aware brackets,
    close-then-open reversal and exit latch.
    """

    def __init__(self, config: DynamicTrendBreakthroughEmaCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.swing_high_length < 1 or config.swing_low_length < 1:
            raise ValueError("swing_high_length and swing_low_length must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._highs: deque[float] = deque(maxlen=int(config.swing_high_length))
        self._lows: deque[float] = deque(maxlen=int(config.swing_low_length))
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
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
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
                trade=False,
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        # Existing Pine exit orders are eligible throughout the next bar.
        bracket_hit = in_position and self._bracket_hit(high=high, low=low, is_long=is_long)
        side, swing_high, swing_low = self._advance(
            high=high,
            low=low,
            close=close,
            trade=True,
        )

        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if bracket_hit or (in_position and self._average_entry() is None):
            # Bracket breach, or a net position without a strategy position record.
            self._clear_brackets()
            self._latch_exit(True)
            return
        if in_position and (self._stop_price <= 0.0 or self._take_profit_price <= 0.0):
            # Restart without brackets: rebuild them from the current rolling extremes.
            if is_long:
                self._set_brackets(stop=swing_low, take_profit=swing_high)
            else:
                self._set_brackets(stop=swing_high, take_profit=swing_low)

        if side is None or self._has_pending():
            return

        if side == OrderSide.BUY:
            if is_short:
                self._close_then_open(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
            self._set_brackets(stop=swing_low, take_profit=swing_high)
            return

        if is_long:
            self._close_then_open(OrderSide.SELL, close)
        elif not is_short:
            self._enter(OrderSide.SELL, close)
        self._set_brackets(stop=swing_high, take_profit=swing_low)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _close_then_open(self, side: OrderSide, price: float) -> None:
        # Close the opposite position first; open only once actually flat.
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _advance(
        self,
        *,
        high: float,
        low: float,
        close: float,
        trade: bool,
    ) -> tuple[OrderSide | None, float, float]:
        """Advance indicators and return ``(side, swing_high, swing_low)``."""
        self._highs.append(high)
        self._lows.append(low)
        self._ema.update_raw(close)
        current_ema = float(self._ema.value)
        side: OrderSide | None = None
        if trade and self._ema.initialized:
            buy, sell = self._signal(
                prev_close=self._prev_close,
                prev_ema=self._prev_ema,
                close=close,
                ema=current_ema,
            )
            if buy:
                side = OrderSide.BUY
            elif sell:
                side = OrderSide.SELL
        self._prev_close = close
        self._prev_ema = current_ema
        return side, max(self._highs), min(self._lows)

    @staticmethod
    def _signal(
        *,
        prev_close: float | None,
        prev_ema: float | None,
        close: float,
        ema: float,
    ) -> tuple[bool, bool]:
        """Return ``(buy, sell)`` using the exact FMZ boolean conditions."""
        if prev_close is None or prev_ema is None:
            return False, close < ema
        buy = prev_close <= prev_ema and close > ema
        crossunder = prev_close >= prev_ema and close < ema
        sell = crossunder or close < ema
        return buy, sell

    def _set_brackets(self, *, stop: float, take_profit: float) -> None:
        self._stop_price = stop
        self._take_profit_price = take_profit

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_ema = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
