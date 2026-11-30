from __future__ import annotations

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from datetime import timedelta
from math import log10

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._pending_gain = 0.0
        self._pending_loss = 0.0
        self._pending_count = 0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._pending_gain += gain
            self._pending_loss += loss
            self._pending_count += 1
            if self._pending_count < self._length:
                return None
            self._avg_gain = self._pending_gain / self._length
            self._avg_loss = self._pending_loss / self._length
        else:
            self._avg_gain = ((self._length - 1) * self._avg_gain + gain) / self._length
            self._avg_loss = ((self._length - 1) * self._avg_loss + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._avg_gain = None
        self._avg_loss = None
        self._pending_gain = 0.0
        self._pending_loss = 0.0
        self._pending_count = 0


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class CiEmaRsiRegimeBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.30
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0

    instrument_id: InstrumentId
    bar_type: BarType
    ci_length: PositiveInt = 11
    rsi_length: PositiveInt = 11
    fast_ema_length: PositiveInt = 7
    slow_ema_length: PositiveInt = 16
    ci_trend_threshold: PositiveFloat = 38.2
    ci_range_threshold: PositiveFloat = 61.8
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    rsi_long_exit: PositiveFloat = 40.0
    rsi_short_exit: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 0.04
    warmup_days: PositiveInt = 30


class CiEmaRsiRegimeBracketFlip(Strategy):
    """Choppiness regime switch with EMA cross and RSI brackets.

    FMZ index 5230 (Adaptive-Multi-State-EMA-RSI-Momentum-Strategy-with-Choppiness-Index-Filter-System.md).
    Trending (CI<38.2): EMA cross entries filtered by RSI; ranging (CI>61.8): RSI extremes.
    Conditional ``strategy.close`` legs ported; 2%/4% brackets refresh from bar close.
    Source ``period: 45m`` → ``1-HOUR-LAST-EXTERNAL``; lengths rescaled 45/60.
    Review 2026-08-20: CI uses Pine ``log10(max-min)`` denominator, not raw span.
    """

    def __init__(self, config: CiEmaRsiRegimeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        ci_len = int(config.ci_length)
        self._highs: deque[float] = deque(maxlen=ci_len + 1)
        self._lows: deque[float] = deque(maxlen=ci_len + 1)
        self._atr_history: deque[float] = deque(maxlen=ci_len)
        self._atr = _WilderAtr(ci_len)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close, high, low, trending, ranging, bullish, bearish, rsi = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._refresh_brackets(close, long=is_long)
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        if trending and is_long and not bullish:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        if trending and is_short and not bearish:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False
        if ranging and is_long and rsi > float(self.config.rsi_long_exit):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        if ranging and is_short and rsi < float(self.config.rsi_short_exit):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False

        if self._has_pending():
            return

        long_entry = short_entry = False
        if trending:
            long_entry = bullish and rsi < float(self.config.rsi_overbought)
            short_entry = bearish and rsi > float(self.config.rsi_oversold)
        elif ranging:
            long_entry = rsi < float(self.config.rsi_oversold)
            short_entry = rsi > float(self.config.rsi_overbought)

        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._refresh_brackets(close, long=True)
        elif short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._refresh_brackets(close, long=False)

    def _choppiness(self) -> float | None:
        ci_len = int(self.config.ci_length)
        if len(self._highs) <= ci_len or len(self._lows) <= ci_len or len(self._atr_history) < ci_len:
            return None
        highs = list(self._highs)
        lows = list(self._lows)
        ref_high = max(highs[-ci_len - 1], highs[-1])
        ref_low = min(lows[-ci_len - 1], lows[-1])
        span = ref_high - ref_low
        if span <= 0.0:
            return None
        sum_atr = sum(self._atr_history)
        if sum_atr <= 0.0:
            return None
        high_low_range = log10(span)
        if high_low_range <= 0.0:
            return None
        ratio = sum_atr / high_low_range
        if ratio <= 0.0:
            return None
        return 100.0 * (log10(ratio) / log10(ci_len))

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_fast = self._prev_fast
        prior_slow = self._prev_slow
        self._highs.append(high)
        self._lows.append(low)
        atr_val = self._atr.update(high, low, close)
        if atr_val is not None:
            self._atr_history.append(atr_val)
        rsi_val = self._rsi.update(close)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        ci = self._choppiness()
        if (
            ci is None
            or rsi_val is None
            or not self._fast.initialized
            or not self._slow.initialized
        ):
            if self._fast.initialized:
                self._prev_fast = self._fast.value
            if self._slow.initialized:
                self._prev_slow = self._slow.value
            return None
        fast = self._fast.value
        slow = self._slow.value
        bullish = (
            prior_fast is not None
            and prior_slow is not None
            and _crossed_over(prior_fast, prior_slow, fast, slow)
        )
        bearish = (
            prior_fast is not None
            and prior_slow is not None
            and _crossed_over(prior_slow, prior_fast, slow, fast)
        )
        self._prev_fast = fast
        self._prev_slow = slow
        trending = ci < float(self.config.ci_trend_threshold)
        ranging = ci > float(self.config.ci_range_threshold)
        if not trade:
            return None
        return close, high, low, trending, ranging, bullish, bearish, rsi_val

    def _refresh_brackets(self, close: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if long:
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + tp)
        else:
            self._stop_price = close * (1.0 + sl)
            self._take_profit_price = close * (1.0 - tp)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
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

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_slug="ci-ema-rsi-regime-bracket-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="ci-ema-rsi-regime-bracket-flip", instrument_id=str(self.config.instrument_id),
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
        self._highs.clear()
        self._lows.clear()
        self._atr_history.clear()
        self._atr.reset()
        self._rsi.reset()
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
