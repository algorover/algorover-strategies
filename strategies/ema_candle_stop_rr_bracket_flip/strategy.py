from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-candle-stop-rr-bracket-flip"


def _is_candle_stop(
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    trend: str,
    shadow_ratio: float,
) -> bool:
    body = abs(close - open_)
    if body <= 0.0:
        return False
    upper_shadow = high - max(open_, close)
    lower_shadow = min(open_, close) - low
    if trend == "up":
        return lower_shadow >= shadow_ratio * body and upper_shadow < body and close > open_
    if trend == "down":
        return upper_shadow >= shadow_ratio * body and lower_shadow < body and close < open_
    return False


class EmaCandleStopRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 90
    sr_lookback: PositiveInt = 30
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    shadow_ratio: PositiveFloat = 0.8
    stop_loss_pct: PositiveFloat = 2.5
    long_take_profit_pct: PositiveFloat = 7.0
    short_take_profit_pct: PositiveFloat = 6.0
    min_risk_reward: PositiveFloat = 3.0
    warmup_days: PositiveInt = 100
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCandleStopRrBracketFlip(Strategy):
    """EMA trend candle-stop entries with RR bracket exits.

    FMZ index 4632 (Exponential-Moving-Average-Candle-Stop-Trading-Strategy.md).
    Trend from EMA20 vs EMA90; candle-stop pattern in trend; skip entries while
    breakout flag is set (close beyond 30-bar support/resistance). Long anytime
    in uptrend; short in downtrend only when RSI >= 70. Exits at 2.5% stop or
    take-profit with risk-reward >= 3 (7% long / 6% short). Pine exit block
    bug on mixed trend/position is corrected to side-aware exits. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries happen only while flat. The 2.5% stop is recorded
    only when an entry is submitted; without a recorded stop (e.g. after a restart) it is
    rebuilt as ``stop_loss_pct`` from the actual average entry price, and a net position
    without a strategy position record is closed. A stop hit cancels open orders and
    latches reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop fallback from the
    actual fill and exit latch.
    """

    def __init__(self, config: EmaCandleStopRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._lows: deque[float] = deque(maxlen=int(config.sr_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.sr_lookback))
        self._breakout_detected = False
        self._entry_price = 0.0
        self._vol_stop = 0.0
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
        trade_id = self.config.instrument_id
        trend, long_entry, short_entry = self._advance(bar, trade=True)
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        in_position = is_long or is_short
        if in_position or self._exit_pending:
            entry = self._average_entry() if in_position else 0.0
            # No strategy position record (e.g. after restart): exit rather than hold unprotected.
            stop_hit = in_position and (entry <= 0.0 or self._stop_hit(high, low, entry, is_long=is_long))
            if self._exit_pending or stop_hit:
                if self._latch_exit(in_position):
                    return
                is_long = is_short = in_position = False
            else:
                if is_long:
                    profit_pct = (close - entry) / entry * 100.0
                    loss_pct = (entry - close) / entry * 100.0
                    rr = profit_pct / loss_pct if loss_pct > 0.0 else (99999.0 if profit_pct > 0.0 else 0.0)
                    take_profit = profit_pct >= float(self.config.long_take_profit_pct) and rr >= float(
                        self.config.min_risk_reward
                    )
                else:
                    profit_pct = (entry - close) / entry * 100.0
                    loss_pct = (close - entry) / entry * 100.0
                    rr = profit_pct / loss_pct if loss_pct > 0.0 else (99999.0 if profit_pct > 0.0 else 0.0)
                    take_profit = profit_pct >= float(self.config.short_take_profit_pct) and rr >= float(
                        self.config.min_risk_reward
                    )
                if take_profit:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._reset_position()
                    is_long = is_short = False

        if self._has_pending():
            return

        if not is_long and not is_short and not self._breakout_detected:
            sl_frac = float(self.config.stop_loss_pct) / 100.0
            if long_entry and trend == "up":
                if self._enter(OrderSide.BUY, close):
                    self._entry_price = close
                    self._vol_stop = close * (1.0 - sl_frac)
            elif short_entry and trend == "down":
                if self._enter(OrderSide.SELL, close):
                    self._entry_price = close
                    self._vol_stop = close * (1.0 + sl_frac)

    def _stop_hit(self, high: float, low: float, entry: float, *, is_long: bool) -> bool:
        # A stop recorded at entry is kept; the actual fill is the fallback reference.
        if self._vol_stop > 0.0:
            return low <= self._vol_stop if is_long else high >= self._vol_stop
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._reset_position()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[str, bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        trend = "neutral"
        long_entry = short_entry = False
        if not (self._ema_fast.initialized and self._ema_slow.initialized):
            return trend, long_entry, short_entry
        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        if ema_fast > ema_slow:
            trend = "up"
        elif ema_fast < ema_slow:
            trend = "down"
        if len(self._highs) >= int(self.config.sr_lookback):
            support = min(self._lows)
            resistance = max(self._highs)
            if trend == "up" and close > resistance:
                self._breakout_detected = True
            elif trend == "down" and close < support:
                self._breakout_detected = True
        if trade and not self._breakout_detected:
            candle = _is_candle_stop(
                open_=open_,
                high=high,
                low=low,
                close=close,
                trend=trend,
                shadow_ratio=float(self.config.shadow_ratio),
            )
            rsi = float(self._rsi.value) * 100.0 if self._rsi.initialized else 0.0
            if candle and trend == "up":
                long_entry = True
            if candle and trend == "down" and self._rsi.initialized and rsi >= float(self.config.rsi_overbought):
                short_entry = True
        return trend, long_entry, short_entry

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open) if positions[0].avg_px_open else 0.0

    def _reset_position(self) -> None:
        self._entry_price = 0.0
        self._vol_stop = 0.0
        self._breakout_detected = False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._highs.clear()
        self._lows.clear()
        self._reset_position()
        self._breakout_detected = False
        self._exit_pending = False
