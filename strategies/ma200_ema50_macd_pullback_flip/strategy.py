from __future__ import annotations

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

STRATEGY_SLUG = "ma200-ema50-macd-pullback-flip"


def _barssince(condition: bool, prev_age: int) -> int:
    return 0 if condition else prev_age + 1


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self._prev_line = 0.0
        self._prev_signal = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self._prev_line = self.line
        self._prev_signal = float(self.signal.value) if self.signal.initialized else 0.0
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def bullish_cross(self) -> bool:
        if not self.initialized:
            return False
        sig = float(self.signal.value)
        return _crossed_over(self._prev_line, self._prev_signal, self.line, sig)

    def bearish_cross(self) -> bool:
        if not self.initialized:
            return False
        sig = float(self.signal.value)
        return _crossed_under(self._prev_line, self._prev_signal, self.line, sig)


class Ma200Ema50MacdPullbackFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma200_length: PositiveInt = 200
    ema50_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    pullback_lookback: PositiveInt = 5
    risk_reward_ratio: PositiveFloat = 1.5
    use_trailing_stop: bool = True
    trailing_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class Ma200Ema50MacdPullbackFlip(Strategy):
    """MA200 trend with EMA50 pullback, RSI and MACD bracket flip.

    FMZ index 4290 (Multi-Indicator-Trend-Following-Momentum-Trading-Strategy.md).
    Long when close above MA(200), MACD bullish cross, RSI above 50, and close
    touched EMA(50) within ``pullback_lookback`` bars; mirrored short below MA200.
    Brackets follow Pine ``risk_reward_ratio`` stop/limit formulas; optional trail
    activation at ``trailing_pct`` below/above entry. Source ``period: 1h`` on
    ``1-HOUR-LAST-EXTERNAL``. Short Pine limit can be negative at default RRR;
    short take-profit uses symmetric ``1/(1+RRR)`` reward fraction.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replaces balance-based sizing). An
    opposite signal closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders; the new
    side's brackets are set when it is opened. The source ``1/(1+RRR)`` stop sits 40%
    from entry at the default ratio, so an added ``stop_loss_pct`` loss exit (not in the
    source) closes when a completed bar breaches the percentage from the actual average
    entry price. After a restart without bracket state the source brackets and trail
    anchor are rebuilt from the actual average entry; a net position without a strategy
    position record is closed. Every exit latches (cancel open orders, keep closing
    reduce-only) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, restart bracket rebuild and exit latch.
    """

    def __init__(self, config: Ma200Ema50MacdPullbackFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma200 = SimpleMovingAverage(int(config.ma200_length))
        self._ema50 = ExponentialMovingAverage(int(config.ema50_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._since_below_ema = 999
        self._since_above_ema = 999
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_anchor = 0.0
        self._trail_active = False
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._stop_hit(high, low, close, is_long=is_long)
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if exit_hit:
                self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if long_sig is None or self._has_pending():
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
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool | None]:
        close = bar.close.as_double()
        self._ma200.update_raw(close)
        self._ema50.update_raw(close)
        self._rsi.update_raw(close)
        self._macd.update_raw(close)
        ema_val = float(self._ema50.value) if self._ema50.initialized else close
        self._since_below_ema = _barssince(close < ema_val, self._since_below_ema)
        self._since_above_ema = _barssince(close > ema_val, self._since_above_ema)
        if not (
            self._ma200.initialized
            and self._ema50.initialized
            and self._rsi.initialized
            and self._macd.initialized
        ):
            return None, None
        ma_val = float(self._ma200.value)
        rsi_val = float(self._rsi.value) * 100.0
        lookback = int(self.config.pullback_lookback)
        long_sig = (
            close > ma_val
            and self._macd.bullish_cross()
            and rsi_val > 50.0
            and self._since_below_ema < lookback
        )
        short_sig = (
            close < ma_val
            and self._macd.bearish_cross()
            and rsi_val < 50.0
            and self._since_above_ema < lookback
        )
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _set_brackets(self, anchor: float, *, is_long: bool) -> None:
        """Source Pine risk-reward brackets and trail activation anchor."""
        rr = float(self.config.risk_reward_ratio)
        risk_frac = 1.0 / (1.0 + rr)
        trail = float(self.config.trailing_pct) / 100.0
        if is_long:
            self._take_profit_price = anchor * (1.0 + rr)
            self._stop_price = anchor * (1.0 - risk_frac)
            self._trail_anchor = anchor * (1.0 - trail)
        else:
            self._take_profit_price = anchor * (1.0 - risk_frac)
            self._stop_price = anchor * (1.0 + risk_frac)
            self._trail_anchor = anchor * (1.0 + trail)
        if not self.config.use_trailing_stop:
            self._trail_anchor = 0.0
        self._trail_active = False

    def _stop_hit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        """Added percent stop from the actual average fill, then source brackets/trail."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            self._set_brackets(entry, is_long=is_long)  # restart: rebuild from actual fill
        pct = float(self.config.stop_loss_pct)
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long and low * 100.0 <= entry * (100.0 - pct):
            return True
        if not is_long and high * 100.0 >= entry * (100.0 + pct):
            return True
        return self._bracket_or_trail_hit(long=is_long, high=high, low=low, close=close)

    def _bracket_or_trail_hit(self, *, long: bool, high: float, low: float, close: float) -> bool:
        if self._stop_price > 0.0:
            if long and low <= self._stop_price:
                return True
            if not long and high >= self._stop_price:
                return True
        if self._take_profit_price > 0.0:
            if long and high >= self._take_profit_price:
                return True
            if not long and low <= self._take_profit_price:
                return True
        if not self.config.use_trailing_stop:
            return False
        trail_pct = float(self.config.trailing_pct) / 100.0
        if long:
            if not self._trail_active and close <= self._trail_anchor:
                self._trail_active = True
                self._stop_price = close * (1.0 - trail_pct)
            elif self._trail_active:
                self._stop_price = max(self._stop_price, close * (1.0 - trail_pct))
                if low <= self._stop_price:
                    return True
        else:
            if not self._trail_active and close >= self._trail_anchor:
                self._trail_active = True
                self._stop_price = close * (1.0 + trail_pct)
            elif self._trail_active:
                self._stop_price = min(self._stop_price, close * (1.0 + trail_pct))
                if high >= self._stop_price:
                    return True
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_anchor = 0.0
        self._trail_active = False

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
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_brackets(price, is_long=side == OrderSide.BUY)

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
        self._since_below_ema = self._since_above_ema = 999
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
