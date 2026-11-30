from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


STRATEGY_SLUG = "ema-rsi-vol-candle-atr-bracket-flip"


class EmaRsiVolCandleAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    volume_ma_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_tp_mult: PositiveFloat = 3.0
    trail_atr_mult: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiVolCandleAtrBracketFlip(Strategy):
    """EMA cross with RSI, volume, candle break, and ATR bracket trail flip.

    FMZ index 4002 (Multi-Indicator-Trend-Following-Strategy-with-ATR-Dynamic-Stop-
    Loss-Take-Profit.md). Long on fast/slow EMA cross up with RSI below overbought,
    volume above SMA, and close above prior high; short mirrored with prior low break.
    Entry sets ATR stop/take-profit and ATR trail distance. Title cites 15m but
    backtest ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry (with its ATR brackets) until ``on_position_closed`` proves the
    account flat with no pending orders. The ATR stop fixed at the entry signal close is the
    loss exit; a stop, take-profit or trail breach, or a position without known brackets
    (restart/external), closes reduce-only and latches (cancel open orders, keep closing)
    until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit latch.
    """

    def __init__(self, config: EmaRsiVolCandleAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._vol_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._has_prev = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
        self._trail_extreme = 0.0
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
        exit_hit = in_position and self._exit_hit(is_long, high, low)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending() or self._atr.value is None:
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        atr = float(self._atr.value)
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, atr)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close, atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, atr_val)

    def _open(self, side: OrderSide, close: float, atr_val: float) -> None:
        self._set_brackets(entry=close, atr=atr_val, long=side == OrderSide.BUY)
        if not self._enter(side, close):
            self._clear_brackets()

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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        prev_high = self._prev_high if self._has_prev else high
        prev_low = self._prev_low if self._has_prev else low
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._vol_ma.update_raw(volume)
        self._atr.update(high, low, close)
        long_sig = short_sig = False
        if (
            trade
            and self._has_prev
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._vol_ma.initialized
            and self._atr.value is not None
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast = float(self._ema_fast.value)
            slow = float(self._ema_slow.value)
            rsi_val = float(self._rsi.value)
            vol_ok = volume > float(self._vol_ma.value)
            long_sig = (
                crossed_over(prev_fast, prev_slow, fast, slow)
                and rsi_val < float(self.config.rsi_overbought)
                and vol_ok
                and close > prev_high
            )
            short_sig = (
                crossed_under(prev_fast, prev_slow, fast, slow)
                and rsi_val > float(self.config.rsi_oversold)
                and vol_ok
                and close < prev_low
            )
        self._prev_high = high
        self._prev_low = low
        if self._ema_fast.initialized and self._ema_slow.initialized:
            self._prev_fast = float(self._ema_fast.value)
            self._prev_slow = float(self._ema_slow.value)
        self._has_prev = True
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, atr: float, long: bool) -> None:
        sl = atr * float(self.config.atr_stop_mult)
        tp = atr * float(self.config.atr_tp_mult)
        trail = atr * float(self.config.trail_atr_mult)
        if long:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
            self._trail_extreme = entry
            self._trail_stop = entry - trail
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp
            self._trail_extreme = entry
            self._trail_stop = entry + trail

    def _exit_hit(self, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Position without known brackets (restart/external): exit rather than hold.
            return True
        if is_long:
            if low <= self._stop_price or high >= self._take_profit_price:
                return True
            if high > self._trail_extreme:
                self._trail_extreme = high
                candidate = self._trail_extreme - self._atr.value * float(self.config.trail_atr_mult)
                if candidate > self._trail_stop:
                    self._trail_stop = candidate
            return low <= self._trail_stop
        if high >= self._stop_price or low <= self._take_profit_price:
            return True
        if low < self._trail_extreme:
            self._trail_extreme = low
            candidate = self._trail_extreme + self._atr.value * float(self.config.trail_atr_mult)
            if candidate < self._trail_stop:
                self._trail_stop = candidate
        return high >= self._trail_stop

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
        self._trail_extreme = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._prev_fast = None
        self._prev_slow = None
        self._has_prev = False
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
