from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-adx-rsi-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class EmaCrossAdxRsiBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 200
    adx_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossAdxRsiBracketFlip(Strategy):
    """EMA cross with ADX filter, RSI gates and percent bracket flip.

    FMZ index 4291 (Multi-Indicator-Trend-Following-Enhanced-Quantitative-Trading-Strategy.md).
    Long on fast EMA crossing above slow EMA with ADX above threshold and RSI above
    oversold; short on bearish cross with ADX filter and RSI below overbought. Brackets
    at 5% take-profit and 2% stop; also close long when RSI exceeds overbought and short
    when RSI falls below oversold. Pine ``request.security`` HTF EMA duplicates the 4h
    chart period and is omitted. Source ``period: 4h`` on ``4-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. When an RSI-extreme close or an opposite signal requires
    closing the open position, the close is submitted reduce-only first and the new
    entry is deferred until ``on_position_closed`` proves the account flat with no
    pending orders. Brackets are recorded only when an entry is submitted; without them
    (e.g. after a restart) they are rebuilt from the actual average entry price and the
    configured percentages, and a net position without a strategy position record is
    closed. A stop hit cancels open orders and latches reduce-only closing until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket rebuild from the actual fill and exit latch.
    """

    def __init__(self, config: EmaCrossAdxRsiBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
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
        self._adx = _DmiAdx(int(config.adx_length), int(config.adx_smoothing))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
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
        long_sig, short_sig, rsi_close_long, rsi_close_short = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._take_profit_hit(long=is_long, high=high, low=low):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        if long_sig is None or self._has_pending():
            return
        closing = False
        if rsi_close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
            closing = True
        if rsi_close_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_short = False
            closing = True
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if closing or is_long or is_short:
            # Close first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            return
        self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(long=side == OrderSide.BUY, price=price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No recorded brackets (e.g. after a restart): rebuild them from the actual fill.
            self._set_brackets(long=is_long, price=entry)
            pct = float(self.config.stop_loss_pct)
            if is_long:
                return low * 100.0 <= entry * (100.0 - pct)
            return high * 100.0 >= entry * (100.0 + pct)
        return low <= self._stop_price if is_long else high >= self._stop_price

    def _take_profit_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        return high >= self._take_profit_price if long else low <= self._take_profit_price

    def _set_brackets(self, *, long: bool, price: float) -> None:
        tp_frac = float(self.config.take_profit_pct) / 100.0
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = price * (1.0 + tp_frac)
            self._stop_price = price * (1.0 - sl_frac)
        else:
            self._take_profit_price = price * (1.0 - tp_frac)
            self._stop_price = price * (1.0 + sl_frac)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[bool | None, bool | None, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._adx.update(high, low, close)
        self._rsi.update_raw(close)
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._adx.initialized
            and self._rsi.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            if self._ema_fast.initialized and self._ema_slow.initialized:
                self._prev_fast = float(self._ema_fast.value)
                self._prev_slow = float(self._ema_slow.value)
            return None, None, False, False
        fast_val = float(self._ema_fast.value)
        slow_val = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value) * 100.0
        adx_val = self._adx.adx
        thresh = float(self.config.adx_threshold)
        long_sig = (
            _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
            and adx_val > thresh
            and rsi_val > float(self.config.rsi_oversold)
        )
        short_sig = (
            _crossed_under(prev_fast, prev_slow, fast_val, slow_val)
            and adx_val > thresh
            and rsi_val < float(self.config.rsi_overbought)
        )
        rsi_close_long = rsi_val > float(self.config.rsi_overbought)
        rsi_close_short = rsi_val < float(self.config.rsi_oversold)
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        if not trade:
            return long_sig, short_sig, rsi_close_long, rsi_close_short
        return long_sig, short_sig, rsi_close_long, rsi_close_short

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._prev_fast = self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
