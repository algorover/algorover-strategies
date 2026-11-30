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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "psar-ema-bb-macd-rsi-bracket"

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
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
        if self._count <= self.period:
            self._up += gain
            self._down += loss
            if self._count == self.period:
                self._up /= self.period
                self._down /= self.period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self.period - 1) + gain) / self.period
        self._down = (self._down * (self.period - 1) + loss) / self.period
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


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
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
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value


class _MacdSmaHist:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = deque(maxlen=fast)
        self._slow = deque(maxlen=slow)
        self._macd_hist: deque[float] = deque(maxlen=signal)
        self.macd = 0.0
        self.signal = 0.0
        self.hist = 0.0
        self._initialized = False

    def update(self, close: float) -> None:
        self._fast.append(close)
        self._slow.append(close)
        if len(self._fast) < self._fast.maxlen or len(self._slow) < self._slow.maxlen:
            return
        fast_ma = sum(self._fast) / len(self._fast)
        slow_ma = sum(self._slow) / len(self._slow)
        self.macd = fast_ma - slow_ma
        self._macd_hist.append(self.macd)
        if len(self._macd_hist) < self._macd_hist.maxlen:
            return
        self.signal = sum(self._macd_hist) / len(self._macd_hist)
        self.hist = self.macd - self.signal
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.uptrend = True
        self.value: float | None = None
        self._ep: float | None = None
        self._af = start
        self._next_bar_sar: float | None = None
        self._bar_index = 0

    def update(self, high: float, low: float, close: float, prev_close: float | None) -> None:
        self._bar_index += 1
        if self._bar_index == 1:
            return
        if self._bar_index == 2 and prev_close is not None:
            if close > prev_close:
                self.uptrend = True
                self._ep = high
                prev_sar = low
            else:
                self.uptrend = False
                self._ep = low
                prev_sar = high
            self.value = prev_sar + self.start * (self._ep - prev_sar)
            self._next_bar_sar = self.value + self._af * (self._ep - self.value)
            return

        first_trend_bar = False
        sar = self._next_bar_sar if self._next_bar_sar is not None else self.value
        if sar is None:
            return
        self.value = sar

        if self.uptrend:
            if sar > low:
                first_trend_bar = True
                self.uptrend = False
                sar = max(self._ep or high, high)
                self._ep = low
                self._af = self.start
        else:
            if sar < high:
                first_trend_bar = True
                self.uptrend = True
                sar = min(self._ep or low, low)
                self._ep = high
                self._af = self.start

        if not first_trend_bar:
            if self.uptrend:
                if high > (self._ep or high):
                    self._ep = high
                    self._af = min(self._af + self.increment, self.maximum)
            elif low < (self._ep or low):
                self._ep = low
                self._af = min(self._af + self.increment, self.maximum)

        self.value = sar
        self._next_bar_sar = sar + self._af * ((self._ep or close) - sar)


class PsarEmaBbMacdRsiBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 1
    rsi_oversold: PositiveFloat = 23.0
    rsi_overbought: PositiveFloat = 72.0
    macd_fast: PositiveInt = 2
    macd_slow: PositiveInt = 4
    macd_signal: PositiveInt = 2
    bb_length: PositiveInt = 3
    bb_stddev: PositiveFloat = 2.0
    ema_length: PositiveInt = 2
    atr_length: PositiveInt = 2
    atr_stop_mult: PositiveFloat = 5.0
    atr_take_profit_mult: PositiveFloat = 5.0
    equity_protect_pct: PositiveFloat = 0.01
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PsarEmaBbMacdRsiBracket(Strategy):
    """PSAR trend with EMA/BB cross, MACD histogram, and RSI bracket exits.

    FMZ index 3819 (Multifactor-Dynamic-Money-Management-Strategy.md). Long when
    PSAR uptrend, EMA crosses above BB basis, MACD hist > 0, and RSI > overbought;
    short on mirrored legs. ATR multiples replace forex pip ``strategy.exit`` stops;
    equity protection closes all on floating loss breach. Source ``period: 10m`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance has no 10m); bar lengths rescaled 5→1,
    12/26/9→2/4/2, 17→3, 10→2, 14→2.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Equity protection measures floating loss against the
    configured ``initial_capital`` sizing budget (no account balance reads). ATR stop and
    equity protection exits cancel open orders and latch reduce-only closes until flat with
    nothing pending; take-profit and opposite-signal closes defer any new entry until
    ``on_position_closed`` proves the account flat with no pending orders. After a restart
    an open position without a recorded stop rebuilds it from ``avg_px_open`` and the last
    ATR, or is latch-closed when that is impossible.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    exit latch and restart stop rebuild.
    Changelog 2026-08-17: review C1 10m→1h length rescale.
    """

    def __init__(self, config: PsarEmaBbMacdRsiBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.equity_protect_pct < 1.0:
            raise ValueError("equity_protect_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = max(
            int(config.bb_length),
            int(config.macd_slow),
            int(config.ema_length),
            int(config.atr_length),
            int(config.rsi_length),
        ) + 5
        self._closes: deque[float] = deque(maxlen=hist)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _MacdSmaHist(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._atr = _WilderAtr(int(config.atr_length))
        self._psar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_ema: float | None = None
        self._prev_bb_basis: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._last_atr: float | None = None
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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signals is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_now = self._exit_pending
        if in_position and not exit_now:
            if self._equity_stopout(close) or not self._restore_stop(is_long):
                exit_now = True
            elif is_long and self._stop_price > 0.0 and low <= self._stop_price:
                exit_now = True
            elif is_short and self._stop_price > 0.0 and high >= self._stop_price:
                exit_now = True
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending():
            return

        closing = False
        if is_long:
            if (self._take_profit_price > 0.0 and high >= self._take_profit_price) or short_sig:
                closing = True
        elif is_short:
            if (self._take_profit_price > 0.0 and low <= self._take_profit_price) or long_sig:
                closing = True
        if closing:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = self._take_profit_price = 0.0
        elif in_position:
            return

        side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
        if side is None:
            return
        if closing:
            # Open the new side only once the old one is actually flat.
            self._deferred_entry = (side, close)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _restore_stop(self, is_long: bool) -> bool:
        """Rebuild a missing ATR stop from the actual average entry; False when impossible."""
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        atr = self._last_atr
        if avg <= 0.0 or atr is None or atr <= 0.0:
            return False
        self._set_brackets(OrderSide.BUY if is_long else OrderSide.SELL, avg, atr)
        return True

    def _set_brackets(self, side: OrderSide, price: float, atr: float) -> None:
        stop_dist = atr * float(self.config.atr_stop_mult)
        tp_dist = atr * float(self.config.atr_take_profit_mult)
        if side == OrderSide.BUY:
            self._stop_price = price - stop_dist
            self._take_profit_price = price + tp_dist
        else:
            self._stop_price = price + stop_dist
            self._take_profit_price = price - tp_dist

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._stop_price = self._take_profit_price = 0.0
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._closes[-1] if self._closes else None
        self._closes.append(close)
        self._rsi.update(close)
        self._macd.update(close)
        atr = self._atr.update(high, low, close)
        self._psar.update(high, low, close, prev_close)

        bb_len = int(self.config.bb_length)
        if (
            len(self._closes) < bb_len
            or not self._rsi.initialized
            or not self._macd.initialized
            or atr is None
            or self._psar.value is None
        ):
            return None

        window = list(self._closes)[-bb_len:]
        bb_basis = sum(window) / bb_len
        self._ema.update_raw(close)
        if not self._ema.initialized:
            return None
        ema_val = float(self._ema.value)
        prev_ema = self._prev_ema if self._prev_ema is not None else ema_val
        prev_bb = self._prev_bb_basis if self._prev_bb_basis is not None else bb_basis

        long_sig = (
            self._psar.uptrend
            and _crossed_over(prev_ema, prev_bb, ema_val, bb_basis)
            and self._macd.hist > 0.0
            and self._rsi.value > float(self.config.rsi_overbought)
        )
        short_sig = (
            not self._psar.uptrend
            and _crossed_under(prev_ema, prev_bb, ema_val, bb_basis)
            and self._macd.hist < 0.0
            and self._rsi.value < float(self.config.rsi_oversold)
        )

        self._prev_ema = ema_val
        self._prev_bb_basis = bb_basis

        if trade:
            self._last_atr = atr
        return long_sig, short_sig

    def _equity_stopout(self, last: float) -> bool:
        """Floating loss beyond ``equity_protect_pct`` of the configured sizing budget."""
        if self.instrument is None:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        last_px = self.instrument.make_price(last)
        floating = sum(position.unrealized_pnl(last_px).as_double() for position in positions)
        budget = float(self.config.initial_capital)
        return floating < 0.0 and abs(floating) / budget > float(self.config.equity_protect_pct)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        atr = self._last_atr
        if atr is not None and atr > 0.0:
            self._set_brackets(side, price, atr)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._closes.clear()
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._macd = _MacdSmaHist(
            int(self.config.macd_fast),
            int(self.config.macd_slow),
            int(self.config.macd_signal),
        )
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._psar = _ParabolicSar(
            float(self.config.sar_start),
            float(self.config.sar_increment),
            float(self.config.sar_maximum),
        )
        self._ema = ExponentialMovingAverage(int(self.config.ema_length))
        self._prev_ema = None
        self._prev_bb_basis = None
        self._stop_price = self._take_profit_price = 0.0
        self._last_atr = None
        self._exit_pending = False
        self._deferred_entry = None
