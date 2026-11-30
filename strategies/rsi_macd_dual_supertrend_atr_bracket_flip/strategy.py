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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-macd-dual-supertrend-atr-bracket-flip"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = fast
        self._slow = slow
        self._signal_period = signal
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self.macd = 0.0
        self.signal = 0.0
        self._macd_history: deque[float] = deque(maxlen=3)
        self._signal_warmup = 0
        self.initialized = False

    def update(self, close: float) -> None:
        self._fast_ema = _ema_next(self._fast_ema, close, self._fast)
        self._slow_ema = _ema_next(self._slow_ema, close, self._slow)
        if self._fast_ema is None or self._slow_ema is None:
            return
        self.macd = self._fast_ema - self._slow_ema
        self._macd_history.append(self.macd)
        self._signal_ema = _ema_next(self._signal_ema, self.macd, self._signal_period)
        if self._signal_ema is not None:
            self.signal = self._signal_ema
            self._signal_warmup += 1
        if self._signal_warmup >= self._signal_period and len(self._macd_history) >= 3:
            self.initialized = True

    def is_rising(self) -> bool:
        if len(self._macd_history) < 3:
            return False
        values = list(self._macd_history)
        return values[-1] > values[-2] and values[-2] > values[-3]

    def is_falling(self) -> bool:
        if len(self._macd_history) < 3:
            return False
        values = list(self._macd_history)
        return values[-1] < values[-2] and values[-2] < values[-3]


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


class _CustomSupertrend:
    """Pine custom supertrend from FMZ 3989 source."""

    def __init__(self, factor: float, length: int) -> None:
        self._atr = _WilderAtr(length)
        self._factor = factor
        self._trend: float | None = None
        self.direction = 0

    def update(self, high: float, low: float, close: float) -> int | None:
        atr = self._atr.update(high, low, close)
        if atr is None:
            return None
        src = (high + low) / 2.0
        up = src - self._factor * atr
        down = src + self._factor * atr
        if self._trend is None:
            self._trend = up
        elif self._trend > up:
            self._trend = max(up, self._trend)
        else:
            self._trend = min(down, self._trend)
        self.direction = 1 if self._trend == up else -1
        return self.direction


class RsiMacdDualSupertrendAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 5
    macd_slow_length: PositiveInt = 13
    macd_signal_length: PositiveInt = 9
    atr_length: PositiveInt = 14
    atr_sl_multiplier: PositiveFloat = 1.0
    atr_tp_multiplier: PositiveFloat = 2.5
    atr_trail_multiplier: PositiveFloat = 1.0
    supertrend_factor_1: PositiveFloat = 2.0
    supertrend_factor_2: PositiveFloat = 7.0
    supertrend_length: PositiveInt = 9
    rsi_long_threshold: PositiveFloat = 35.0
    rsi_short_threshold: PositiveFloat = 65.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMacdDualSupertrendAtrBracketFlip(Strategy):
    """RSI, MACD momentum and dual custom SuperTrend entries with ATR brackets.

    FMZ index 3989. Long when RSI below 35, MACD above signal with two rising bars,
    both SuperTrend directions bullish; short mirrored. ATR stop, limit and trail
    refreshed each bar from close per Pine ``strategy.exit``. Source 1h bars.

    Review 2026-08-18: MACD switched from SMA to EMA to match Pine ``ta.macd``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. An opposite signal closes
    the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders.
    The close-refreshed ATR stop/limit is re-anchored every bar and is not a loss exit, so
    V3 adds ``stop_loss_pct`` from the actual average entry price (restart safe). Any exit,
    or a position without a strategy record, cancels open orders and latches reduce-only
    closes until actually flat with nothing pending. After a restart the trail extreme is
    re-seeded from the actual average entry instead of zero.
    """

    def __init__(self, config: RsiMacdDualSupertrendAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be at least 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _MacdEmaSignal(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._atr = _WilderAtr(int(config.atr_length))
        self._st1 = _CustomSupertrend(float(config.supertrend_factor_1), int(config.supertrend_length))
        self._st2 = _CustomSupertrend(float(config.supertrend_factor_2), int(config.supertrend_length))
        self._extreme = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        atr_val = self._atr.value
        exit_hit = False
        if in_position:
            if self._extreme <= 0.0:
                # Restart: no in-memory extreme; seed it from the actual average entry.
                self._extreme = self._entry_price() or close
            exit_hit = self._stop_hit(high, low, is_long=is_long) or (
                atr_val is not None and self._bracket_exit(is_long, high, low, close, atr_val)
            )
            if not exit_hit:
                if is_long:
                    self._extreme = max(self._extreme, high)
                else:
                    self._extreme = min(self._extreme, low)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            self._extreme = 0.0
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side, extreme = OrderSide.BUY, high
        elif short_sig and not is_short:
            side, extreme = OrderSide.SELL, low
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, extreme)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)
        self._extreme = extreme

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, extreme = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)
        self._extreme = extreme

    def _bracket_exit(
        self,
        is_long: bool,
        high: float,
        low: float,
        close: float,
        atr_val: float,
    ) -> bool:
        sl = float(self.config.atr_sl_multiplier) * atr_val
        tp = float(self.config.atr_tp_multiplier) * atr_val
        trail = float(self.config.atr_trail_multiplier) * atr_val
        if is_long:
            stop = close - sl
            limit = close + tp
            trail_stop = self._extreme - trail
            return low <= stop or low <= trail_stop or high >= limit
        stop = close + sl
        limit = close - tp
        trail_stop = self._extreme + trail
        return high >= stop or high >= trail_stop or low <= limit

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._rsi.update(close)
        self._macd.update(close)
        self._atr.update(high, low, close)
        d1 = self._st1.update(high, low, close)
        d2 = self._st2.update(high, low, close)
        if not (
            self._rsi.initialized
            and self._macd.initialized
            and d1 is not None
            and d2 is not None
            and self._atr.value is not None
        ):
            return None
        rsi_val = self._rsi.value
        long_sig = (
            rsi_val < float(self.config.rsi_long_threshold)
            and self._macd.macd > self._macd.signal
            and self._macd.is_rising()
            and d1 == 1
            and d2 == 1
        )
        short_sig = (
            rsi_val > float(self.config.rsi_short_threshold)
            and self._macd.macd < self._macd.signal
            and self._macd.is_falling()
            and d1 == -1
            and d2 == -1
        )
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit: ``stop_loss_pct`` from the actual average entry price (restart safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        self._extreme = 0.0
        self._exit_pending = False
        self._deferred_entry = None
