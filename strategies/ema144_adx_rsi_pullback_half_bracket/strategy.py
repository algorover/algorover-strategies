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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema144-adx-rsi-pullback-half-bracket"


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

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _AdxOnly:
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
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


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

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class Ema144AdxRsiPullbackHalfBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 55
    ema_slow: PositiveInt = 144
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 30.0
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 45.0
    rsi_overbought: PositiveFloat = 55.0
    atr_length: PositiveInt = 12
    atr_stop_mult: PositiveFloat = 1.5
    rolling_length: PositiveInt = 50
    half_tp_pct: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema144AdxRsiPullbackHalfBracket(Strategy):
    """EMA55/144 pullback with ADX filter, half rolling-high/low TP, ATR stop.

    FMZ index 4234 (Multi-Technical-Indicator-Dynamic-Wave-Trading-Strategy.md).
    Long when EMA55>EMA144, ADX>30, RSI<45, low<EMA144 and close>EMA144; short
    mirrors. Half position exits at rolling 50-bar high/low; full exit when
    low/high breaches prior close ± ATR(12)×1.5. MACD computed in Pine but unused
    in entry logic. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-18: half TP rolling window includes current bar high/low.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries require a flat account with no pending orders. The
    half take-profit is a reduce-only fraction of the actual position. The added
    ``stop_loss_pct`` loss exit (not in the source) closes when a completed 1-hour bar
    breaches the percentage from the actual average entry price. Stop and ATR full exits
    cancel open orders and latch reduce-only closing until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: Ema144AdxRsiPullbackHalfBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.ema_fast >= config.ema_slow:
            raise ValueError("ema_fast must be less than ema_slow")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._adx = _AdxOnly(int(config.adx_length), int(config.adx_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._highs: deque[float] = deque(maxlen=int(config.rolling_length))
        self._lows: deque[float] = deque(maxlen=int(config.rolling_length))
        self._prev_close: float | None = None
        self._prev_atr: float | None = None
        self._half_taken = False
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        exiting = False
        if self._exit_pending or stop_hit:
            exiting = self._latch_exit(in_position)
        elif in_position:
            # Exits use the prior-bar ATR/rolling state, so they run before _advance.
            self._manage_exits(high=high, low=low, is_long=is_long, is_short=is_short)
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)

        signals = self._advance(bar, trade=True)
        if exiting or self._exit_pending or signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long and not is_short:
            self._half_taken = False
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_sig and not is_short and not is_long:
            self._half_taken = False
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _manage_exits(
        self,
        *,
        high: float,
        low: float,
        is_long: bool,
        is_short: bool,
    ) -> None:
        rolling_len = int(self.config.rolling_length)
        if len(self._highs) >= rolling_len - 1 and not self._half_taken:
            high_window = list(self._highs)[-(rolling_len - 1):] + [high]
            low_window = list(self._lows)[-(rolling_len - 1):] + [low]
            if is_long and high >= max(high_window):
                self._partial_close(float(self.config.half_tp_pct))
                self._half_taken = True
            elif is_short and low <= min(low_window):
                self._partial_close(float(self.config.half_tp_pct))
                self._half_taken = True
        if self._prev_close is not None and self._prev_atr is not None:
            stop_dist = float(self.config.atr_stop_mult) * self._prev_atr
            if is_long and low < self._prev_close - stop_dist:
                self._latch_exit(True)
                self._half_taken = False
            elif is_short and high > self._prev_close + stop_dist:
                self._latch_exit(True)
                self._half_taken = False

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
        self._half_taken = False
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._adx.update(high, low, close)
        atr_val = self._atr.update(high, low, close)
        self._highs.append(high)
        self._lows.append(low)

        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._adx.initialized
            and atr_val is not None
        ):
            self._prev_close = close
            self._prev_atr = atr_val
            return None

        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value)
        adx_val = self._adx.adx
        long_sig = short_sig = False
        if trade:
            trend_long = ema_fast > ema_slow and adx_val > float(self.config.adx_threshold)
            trend_short = ema_fast < ema_slow and adx_val > float(self.config.adx_threshold)
            pullback_long = rsi_val < float(self.config.rsi_oversold)
            pullback_short = rsi_val > float(self.config.rsi_overbought)
            long_sig = (
                trend_long
                and pullback_long
                and low < ema_slow
                and close > ema_slow
            )
            short_sig = (
                trend_short
                and pullback_short
                and high > ema_slow
                and close < ema_slow
            )
        self._prev_close = close
        self._prev_atr = atr_val
        return long_sig, short_sig

    def _partial_close(self, qty_pct: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        position = positions[0]
        raw_qty = float(position.quantity) * qty_pct / 100.0
        try:
            qty = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            return
        if float(qty) <= 0.0:
            return
        side = OrderSide.SELL if position.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._adx.reset()
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_atr = None
        self._half_taken = False
        self._exit_pending = False
