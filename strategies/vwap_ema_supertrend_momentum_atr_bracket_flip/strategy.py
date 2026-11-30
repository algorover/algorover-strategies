from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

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


class _DmiAdx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus_di + minus_di
        dx = abs(plus_di - minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class _PineSupertrend:
    def __init__(self, period: int, factor: float) -> None:
        self._atr = _WilderAtr(period)
        self._factor = factor
        self._upper: float | None = None
        self._lower: float | None = None
        self._supertrend: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> int:
        prev_close = self._atr._prev_close
        atr_was_ready = self._atr.value is not None
        atr = self._atr.update(high, low, close)
        if atr is None:
            return self.direction
        midpoint = (high + low) / 2.0
        raw_upper = midpoint + self._factor * atr
        raw_lower = midpoint - self._factor * atr
        prev_upper = self._upper if self._upper is not None else raw_upper
        prev_lower = self._lower if self._lower is not None else raw_lower
        if prev_close is None or not (raw_lower > prev_lower or prev_close < prev_lower):
            self._lower = prev_lower
        else:
            self._lower = raw_lower
        if prev_close is None or not (raw_upper < prev_upper or prev_close > prev_upper):
            self._upper = prev_upper
        else:
            self._upper = raw_upper
        if not atr_was_ready or self._supertrend is None:
            self.direction = 1
        elif self._supertrend == prev_upper:
            self.direction = -1 if close > self._upper else 1
        else:
            self.direction = 1 if close < self._lower else -1
        self._supertrend = self._lower if self.direction == -1 else self._upper
        return self.direction

    @property
    def initialized(self) -> bool:
        return self._atr.value is not None


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.value: float | None = None
        self._up = True
        self._ep: float | None = None
        self._af = start
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        if self.value is None:
            self._up = close >= self._prev_close
            self.value = min(self._prev_low, low) if self._up else max(self._prev_high, high)
            self._ep = max(self._prev_high, high) if self._up else min(self._prev_low, low)
        else:
            assert self._ep is not None
            candidate = self.value + self._af * (self._ep - self.value)
            if self._up:
                candidate = min(candidate, self._prev_low, low)
                if low < candidate:
                    self._up = False
                    candidate = self._ep
                    self._ep = low
                    self._af = self.start
                elif high > self._ep:
                    self._ep = high
                    self._af = min(self.maximum, self._af + self.increment)
            else:
                candidate = max(candidate, self._prev_high, high)
                if high > candidate:
                    self._up = True
                    candidate = self._ep
                    self._ep = high
                    self._af = self.start
                elif low < self._ep:
                    self._ep = low
                    self._af = min(self.maximum, self._af + self.increment)
            self.value = candidate
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    @property
    def initialized(self) -> bool:
        return self.value is not None


STRATEGY_SLUG = "vwap-ema-supertrend-momentum-atr-bracket-flip"


class VwapEmaSupertrendMomentumAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    supertrend_factor: PositiveFloat = 2.0
    supertrend_length: PositiveInt = 10
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_take_mult: PositiveFloat = 2.25
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.2
    psar_maximum: PositiveFloat = 0.2
    rsi_length: PositiveInt = 14
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    adx_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_smooth: PositiveInt = 3
    adx_min: PositiveFloat = 25.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapEmaSupertrendMomentumAtrBracketFlip(Strategy):
    """VWAP, EMA, SuperTrend, RSI, BB, PSAR, MACD, ADX and stoch confluence flip.

    FMZ index 4004 (多指标趋势跟随与动量结合的高级量化交易策略-Advanced-Multi-Indicator-Trend-Following-and-Momentum-Quantitative-Trading-Strategy.md).
    Long when price is above VWAP/EMA20 with Pine ``superTrendDirection == 1``, RSI>50,
    close above BB mid/PSAR, MACD above signal, ADX>25 and ``ta.stoch(close,14,3,3)>20``;
    short mirrors with direction ``-1``. Stop at 1.5×ATR and take at 2.25×ATR; brackets
    refresh each bar while the stance condition holds (Pine ``strategy.exit`` on every bar).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A reversal, or a
    re-entry on the bar of a bracket exit, closes reduce-only first and opens in
    ``on_position_closed`` once the account is flat with nothing pending. Because the ATR
    brackets are re-anchored to the close while the stance holds, the added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: VwapEmaSupertrendMomentumAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._supertrend = _PineSupertrend(int(config.supertrend_length), float(config.supertrend_factor))
        self._atr = _WilderAtr(int(config.atr_length))
        self._psar = _ParabolicSar(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_maximum),
        )
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._adx = _DmiAdx(int(config.adx_length), int(config.adx_length))
        self._bb_closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._stoch_closes: deque[float] = deque(maxlen=int(config.stoch_length))
        self._stoch_raw: deque[float] = deque(maxlen=int(config.stoch_smooth))
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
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
        signals = self._signals(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        closing = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if not (closing and signals.get("exit_blocks_entry", False)):
            holds_long = is_long and not closing
            holds_short = is_short and not closing
            if signals["long"] and not holds_long:
                side = OrderSide.BUY
            elif signals["short"] and not holds_short:
                side = OrderSide.SELL
        if in_position and (closing or side is not None):
            # Close reduce-only first; a new position opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        """Advance indicators, refresh stance brackets and return entries plus bracket exits."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        atr_val = self._atr.value
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        long_sig = short_sig = False
        if signals is not None:
            long_sig, short_sig = signals
            if atr_val is not None:
                if long_sig and is_long:
                    self._set_brackets(close, atr_val, long=True)
                elif short_sig and is_short:
                    self._set_brackets(close, atr_val, long=False)
        exit_long = is_long and self._bracket_hit(long=True, high=high, low=low)
        exit_short = is_short and self._bracket_hit(long=False, high=high, low=low)
        if exit_long or exit_short:
            self._clear_brackets()
        entries_ready = signals is not None and atr_val is not None
        return {"long": entries_ready and long_sig, "short": entries_ready and short_sig,
                "exit_long": exit_long, "exit_short": exit_short}

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        sl_dist = float(self.config.atr_stop_mult) * atr_val
        tp_dist = float(self.config.atr_take_mult) * atr_val
        if long:
            self._stop_price = entry - sl_dist
            self._take_profit_price = entry + tp_dist
        else:
            self._stop_price = entry + sl_dist
            self._take_profit_price = entry - tp_dist

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _stoch_value(self, close: float) -> float | None:
        self._stoch_closes.append(close)
        if len(self._stoch_closes) < self._stoch_closes.maxlen:
            return None
        values = list(self._stoch_closes)
        highest = max(values)
        lowest = min(values)
        raw = 50.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._stoch_raw.append(raw)
        if len(self._stoch_raw) < self._stoch_raw.maxlen:
            return None
        return sum(self._stoch_raw) / len(self._stoch_raw)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        session_date = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        self._session_pv += close * volume
        self._session_volume += volume
        vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

        self._ema.update_raw(close)
        st_dir = self._supertrend.update(high, low, close)
        self._atr.update(high, low, close)
        self._psar.update(high, low, close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._bb_closes.append(close)
        self._adx.update(high, low, close)

        if not (
            self._ema.initialized
            and self._supertrend.initialized
            and self._atr.value is not None
            and self._psar.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._adx.initialized
            and len(self._bb_closes) == self._bb_closes.maxlen
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        stoch_val = self._stoch_value(close)
        if stoch_val is None:
            return None

        bb_values = list(self._bb_closes)
        bb_mid = sum(bb_values) / len(bb_values)
        deviation = sqrt(sum((v - bb_mid) ** 2 for v in bb_values) / len(bb_values))
        _ = deviation  # bb upper/lower unused; Pine only checks close vs mid

        rsi_val = float(self._rsi.value) * 100.0
        psar_val = self._psar.value
        assert psar_val is not None
        signal_line = float(self._macd_signal.value)

        long_sig = (
            close > vwap
            and close > float(self._ema.value)
            and st_dir == 1
            and rsi_val > 50.0
            and close > bb_mid
            and close > psar_val
            and macd_line > signal_line
            and self._adx.adx > float(self.config.adx_min)
            and stoch_val > 20.0
        )
        short_sig = (
            close < vwap
            and close < float(self._ema.value)
            and st_dir == -1
            and rsi_val < 50.0
            and close < bb_mid
            and close < psar_val
            and macd_line < signal_line
            and self._adx.adx > float(self.config.adx_min)
            and stoch_val < 80.0
        )
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _enter(self, side: OrderSide, price: float) -> None:
        atr_val = self._atr.value
        if atr_val is None:
            return
        self._set_brackets(price, atr_val, long=side == OrderSide.BUY)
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
