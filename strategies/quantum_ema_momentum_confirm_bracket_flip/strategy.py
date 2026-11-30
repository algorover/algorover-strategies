from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quantum-ema-momentum-confirm-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pop_stdev(values: deque[float]) -> float:
    n = len(values)
    mean = sum(values) / n
    return sqrt(sum((x - mean) ** 2 for x in values) / n)


def _sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / length


class QuantumEmaMomentumConfirmBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    risk_reward_ratio: PositiveFloat = 3.0
    confirmation_length: PositiveInt = 10
    stdev_length: PositiveInt = 20
    stdev_sma_length: PositiveInt = 50
    ema_trend_fast: PositiveInt = 20
    ema_trend_slow: PositiveInt = 50
    ema_cross_fast: PositiveInt = 10
    ema_cross_slow: PositiveInt = 30
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QuantumEmaMomentumConfirmBracketFlip(Strategy):
    """EMA cross with momentum/volatility/trend confirmation and ATR brackets.

    FMZ index 5592 (Quantum-Precision-Multi-Indicator-Trend-Crossover-Trading-Strategy.md).
    Long when ``mom>0``, rolling stdev above its SMA, EMA20>EMA50, and EMA10 crosses above
    EMA30; short when confirmation fails and EMA10 crosses under EMA30. Brackets at
    ``close +/- atr*2`` with 3:1 reward. Plot-only linreg/sentiment omitted. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-21: ``_advance`` always runs even when orders are pending so
    EMA/ATR/stdev windows stay aligned with Pine.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The entry-fixed
    ATR bracket is the loss exit; a position without bracket state (e.g. after a restart)
    rebuilds it from the actual average entry with the current ATR, or is closed when ATR
    is not ready; a net position without a strategy position record is closed. Bracket
    exits latch until flat with nothing pending.
    """

    def __init__(self, config: QuantumEmaMomentumConfirmBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        stdev_len = int(config.stdev_length)
        confirm_len = int(config.confirmation_length)
        self._closes: deque[float] = deque(maxlen=max(stdev_len, confirm_len) + 5)
        self._stdev_history: deque[float] = deque(maxlen=int(config.stdev_sma_length) + 5)
        self._ema_trend_fast = ExponentialMovingAverage(int(config.ema_trend_fast))
        self._ema_trend_slow = ExponentialMovingAverage(int(config.ema_trend_slow))
        self._ema_cross_fast = ExponentialMovingAverage(int(config.ema_cross_fast))
        self._ema_cross_slow = ExponentialMovingAverage(int(config.ema_cross_slow))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_cross_fast: float | None = None
        self._prev_cross_slow: float | None = None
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
        close = bar.close.as_double()
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if state is None or self._has_pending():
            return
        long_sig, short_sig, atr = state
        if long_sig and not is_long:
            self._set_brackets(close, long=True, atr=atr)
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._set_brackets(close, long=False, atr=atr)
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        prev_fast = self._prev_cross_fast
        prev_slow = self._prev_cross_slow
        self._closes.append(close)
        self._ema_trend_fast.update_raw(close)
        self._ema_trend_slow.update_raw(close)
        self._ema_cross_fast.update_raw(close)
        self._ema_cross_slow.update_raw(close)
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)

        stdev_len = int(self.config.stdev_length)
        confirm_len = int(self.config.confirmation_length)
        if len(self._closes) >= stdev_len:
            stdev_val = _pop_stdev(deque(list(self._closes)[-stdev_len:], maxlen=stdev_len))
            self._stdev_history.append(stdev_val)

        stdev_sma = _sma(self._stdev_history, int(self.config.stdev_sma_length))
        if (
            len(self._closes) <= confirm_len
            or stdev_sma is None
            or not self._ema_trend_fast.initialized
            or not self._ema_trend_slow.initialized
            or not self._ema_cross_fast.initialized
            or not self._ema_cross_slow.initialized
            or not self._atr.initialized
            or prev_fast is None
            or prev_slow is None
        ):
            self._prev_cross_fast = self._ema_cross_fast.value
            self._prev_cross_slow = self._ema_cross_slow.value
            return None

        momentum = close - list(self._closes)[-confirm_len - 1]
        current_stdev = self._stdev_history[-1]
        volatility = current_stdev > stdev_sma
        trend_strength = self._ema_trend_fast.value > self._ema_trend_slow.value
        confirmation = momentum > 0.0 and volatility and trend_strength
        cross_up = _crossed_over(
            prev_fast,
            prev_slow,
            self._ema_cross_fast.value,
            self._ema_cross_slow.value,
        )
        cross_down = _crossed_under(
            prev_fast,
            prev_slow,
            self._ema_cross_fast.value,
            self._ema_cross_slow.value,
        )
        long_sig = confirmation and cross_up
        short_sig = (not confirmation) and cross_down
        atr = float(self._atr.value)
        self._prev_cross_fast = self._ema_cross_fast.value
        self._prev_cross_slow = self._ema_cross_slow.value
        if not trade:
            return None
        return long_sig, short_sig, atr

    def _set_brackets(self, close: float, *, long: bool, atr: float) -> None:
        stop_dist = float(self.config.atr_multiplier) * atr
        tp_dist = stop_dist * float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = close - stop_dist
            self._take_profit_price = close + tp_dist
        else:
            self._stop_price = close + stop_dist
            self._take_profit_price = close - tp_dist

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price == 0.0 and self._take_profit_price == 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Entry-fixed ATR bracket; missing bracket state is rebuilt from the actual fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price == 0.0 and self._take_profit_price == 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0 or not self._atr.initialized:
                return True
            self._set_brackets(entry, long=is_long, atr=float(self._atr.value))
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._clear_brackets()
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
        self._closes.clear()
        self._stdev_history.clear()
        self._prev_cross_fast = None
        self._prev_cross_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
