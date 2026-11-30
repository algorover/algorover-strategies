from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mf-ma-macd-rsi-vwap-bracket"
MIN_BRACKET_PCT = 0.001
MAX_BRACKET_PCT = 0.99


def stochastic_raw(close: float, high: float, low: float, period: int, window_highs: deque[float], window_lows: deque[float]) -> float | None:
    if len(window_highs) < period:
        return None
    highs = list(window_highs)[-period:]
    lows = list(window_lows)[-period:]
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


class MfMaMacdRsiVwapBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 10
    slow_ma_period: PositiveInt = 30
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_period: PositiveInt = 14
    stoch_k_period: PositiveInt = 14
    stoch_d_period: PositiveInt = 3
    vwap_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MfMaMacdRsiVwapBracket(Strategy):
    """MA crossover with MACD, RSI, VWAP, and Stochastic filters plus bracket exits.

    FMZ index 3837 (Multi-factor-Fusion-Strategy-Multi-factor-Fusion-Strategy.md).
    Pine ``request.security(..., \"15\", close)`` drives logic on 15-minute bars.
    Source 15m → ``15-MINUTE-LAST-EXTERNAL``. Bollinger Bands in the article are
    plot-only; executable entries use the five-factor conjunction only.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. Bracket
    exits (stop/target from the entry close) latch: cancel open orders and keep
    closing reduce-only until actually flat. After a restart without recorded
    brackets they are rebuilt from the actual average entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart-safe brackets and exit latch.
    """

    def __init__(self, config: MfMaMacdRsiVwapBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("stop_loss_pct", "take_profit_pct"):
            value = float(getattr(config, name))
            if not MIN_BRACKET_PCT <= value <= MAX_BRACKET_PCT:
                raise ValueError(f"{name} must be within [{MIN_BRACKET_PCT}, {MAX_BRACKET_PCT}]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_period))
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._highs: deque[float] = deque(maxlen=int(config.stoch_k_period))
        self._lows: deque[float] = deque(maxlen=int(config.stoch_k_period))
        self._raw_k: deque[float] = deque(maxlen=int(config.stoch_d_period))
        self._vwap_num = SimpleMovingAverage(int(config.vwap_period))
        self._vwap_den = SimpleMovingAverage(int(config.vwap_period))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._macd_line = 0.0
        self._macd_sig = 0.0
        self._k = 0.0
        self._d = 0.0
        self._vwap = 0.0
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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        bracket_hit = in_position and not self._exit_pending and self._bracket_hit(high, low, is_long)
        if self._exit_pending or bracket_hit:
            if bracket_hit:
                self._reset_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _bracket_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Stop/target from the entry close; rebuilt from avg_px_open after a restart."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0:
                # Net position without a recoverable entry: exit rather than hold unprotected.
                return True
            self._set_brackets(avg, is_long=is_long)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        typical = (high + low + close) / 3.0

        prev_fast = float(self._fast_ma.value) if self._fast_ma.initialized else self._prev_fast
        prev_slow = float(self._slow_ma.value) if self._slow_ma.initialized else self._prev_slow

        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            self._macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(self._macd_line)
            if self._macd_signal.initialized:
                self._macd_sig = float(self._macd_signal.value)
        self._rsi.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        raw = stochastic_raw(close, high, low, int(self.config.stoch_k_period), self._highs, self._lows)
        if raw is not None:
            self._k = raw
            self._raw_k.append(raw)
            if self._raw_k:
                self._d = sum(self._raw_k) / len(self._raw_k)
        self._vwap_num.update_raw(typical * volume)
        self._vwap_den.update_raw(volume)
        if self._vwap_num.initialized and self._vwap_den.initialized and float(self._vwap_den.value) != 0.0:
            self._vwap = float(self._vwap_num.value) / float(self._vwap_den.value)

        long_sig = False
        short_sig = False
        if (
            self._fast_ma.initialized
            and self._slow_ma.initialized
            and self._macd_signal.initialized
            and self._rsi.initialized
            and self._vwap_num.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast = float(self._fast_ma.value)
            slow = float(self._slow_ma.value)
            rsi_val = float(self._rsi.value)
            cross_up = prev_fast <= prev_slow and fast > slow
            cross_dn = prev_fast >= prev_slow and fast < slow
            long_sig = (
                cross_up
                and self._macd_line > self._macd_sig
                and rsi_val > 50.0
                and close > self._vwap
                and self._k > self._d
            )
            short_sig = (
                cross_dn
                and self._macd_line < self._macd_sig
                and rsi_val < 50.0
                and close < self._vwap
                and self._k < self._d
            )

        self._prev_fast = float(self._fast_ma.value) if self._fast_ma.initialized else self._prev_fast
        self._prev_slow = float(self._slow_ma.value) if self._slow_ma.initialized else self._prev_slow
        return long_sig, short_sig

    def _set_brackets(self, entry: float, *, is_long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if is_long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_brackets(price, is_long=side == OrderSide.BUY)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._highs.clear()
        self._lows.clear()
        self._raw_k.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
