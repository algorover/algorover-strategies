from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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

STRATEGY_SLUG = "williams-r-macd-ema-pct-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilliamsR:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return
        highest = max(self._highs)
        lowest = min(self._lows)
        span = highest - lowest
        self.value = -50.0 if span == 0.0 else -100.0 * (highest - close) / span
        self.initialized = True


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.macd = 0.0
        self.signal = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._prev_macd = self.macd
        self._prev_signal = self.signal
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.macd)
        if not self._signal.initialized:
            return
        self.signal = float(self._signal.value)
        self.initialized = True

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_macd, self._prev_signal, self.macd, self.signal)

    def bearish_cross(self) -> bool:
        return _crossed_under(self._prev_macd, self._prev_signal, self.macd, self.signal)


class WilliamsRMacdEmaPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    williams_length: PositiveInt = 14
    williams_overbought: float = -20.0
    williams_oversold: float = -80.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    ema_length: PositiveInt = 55
    stop_loss_pct: PositiveFloat = 0.02
    risk_reward_ratio: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WilliamsRMacdEmaPctBracketFlip(Strategy):
    """Williams %R and MACD cross with EMA trend filter and percent brackets.

    FMZ index 4271 (Multi-Indicator-Momentum-Breakout-Trend-Trading-Strategy.md).
    Long on ``crossover(wpr, oversold)`` with MACD bullish cross and close above
    EMA55; short mirrored. Percent stop and risk-reward take-profit at entry.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry to ``on_position_closed`` once flat with nothing
    pending. A bracket hit latches (cancel open orders, keep closing) until flat. After a
    restart the brackets are rebuilt from the actual average fill, and a net position
    without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch and restart guard.
    """

    def __init__(self, config: WilliamsRMacdEmaPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct (fraction) must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._wpr = _WilliamsR(int(config.williams_length))
        self._macd = _MacdEmaSignal(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_wpr: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = False
        if in_position:
            if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
                # Restart: rebuild the brackets from the actual average fill.
                entry = self._recorded_entry()
                if entry is None:
                    exit_now = True
                else:
                    self._arm_brackets(long=is_long, entry=entry)
            exit_now = exit_now or self._bracket_hit(high=high, low=low, is_long=is_long)
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        self._clear_brackets()
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _recorded_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False


    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._wpr.update(high, low, close)
        self._macd.update(close)
        self._ema.update_raw(close)
        long_sig = short_sig = False
        if (
            trade
            and self._prev_wpr is not None
            and self._wpr.initialized
            and self._wpr.value is not None
            and self._macd.initialized
            and self._ema.initialized
        ):
            wpr_val = self._wpr.value
            oversold = float(self.config.williams_oversold)
            overbought = float(self.config.williams_overbought)
            ema_val = float(self._ema.value)
            wpr_cross_up = self._prev_wpr <= oversold < wpr_val
            wpr_cross_dn = self._prev_wpr >= overbought > wpr_val
            long_sig = wpr_cross_up and self._macd.bullish_cross() and close > ema_val
            short_sig = wpr_cross_dn and self._macd.bearish_cross() and close < ema_val
        if self._wpr.value is not None:
            self._prev_wpr = self._wpr.value
        return long_sig, short_sig

    def _arm_brackets(self, *, long: bool, entry: float) -> None:
        stop_pct = float(self.config.stop_loss_pct)
        tp_pct = stop_pct * float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = entry * (1.0 - stop_pct)
            self._take_profit_price = entry * (1.0 + tp_pct)
        else:
            self._stop_price = entry * (1.0 + stop_pct)
            self._take_profit_price = entry * (1.0 - tp_pct)

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._arm_brackets(long=side == OrderSide.BUY, entry=price)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_wpr = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
