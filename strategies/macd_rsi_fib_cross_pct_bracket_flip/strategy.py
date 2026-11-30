from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-fib-cross-pct-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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

    def reset(self) -> None:
        self._up = 0.0
        self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


class MacdRsiFibCrossPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 90
    macd_slow_length: PositiveInt = 180
    macd_signal_length: PositiveInt = 54
    rsi_length: PositiveInt = 300
    macd_band_length: PositiveInt = 600
    fib_lookback: PositiveInt = 228
    price_sma_length: PositiveInt = 300
    rsi_sma_length: PositiveInt = 300
    golden_ratio: PositiveFloat = 0.729
    fib_ratio: PositiveFloat = 0.50
    long_stop_pct: PositiveFloat = 2.5
    short_stop_pct: PositiveFloat = 2.5
    long_take_profit_pct: PositiveFloat = 7.6
    short_take_profit_pct: PositiveFloat = 7.5
    reverse: bool = False
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdRsiFibCrossPctBracketFlip(Strategy):
    """MACD/RSI/Fibonacci confluence entries with percent brackets.

    FMZ index 5174 — Quant-Bitcoin-Trading-Strategy-Combining-MACD-RSI-and-FIB.md.
    Pine long when MACD line crosses above its EMA signal below the golden-ratio
    MACD band, price and RSI sit below their SMAs, and close is below the 50%
    fib level of a rolling range; short on the mirrored cross. Percent stop/limit
    brackets at entry. ``reverse`` default false. Source ``period: 10m`` remapped
    to ``1-HOUR-LAST-EXTERNAL`` (Binance no 10m); bar lengths rescaled 10→60.
    Review 2026-08-20: corrected rescale (e.g. MACD 15/30/9 → 90/180/54).

    Strategy Refactor V3: entries (only when flat, as before) go through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``); brackets are set only for a submitted entry.
    After a restart without bracket state the brackets are rebuilt from the actual
    average entry; a net position without a strategy position record is closed. Bracket
    exits latch until flat with nothing pending.
    """

    def __init__(self, config: MacdRsiFibCrossPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        for name in ("long_stop_pct", "short_stop_pct"):
            if not 0.1 <= getattr(config, name) < 100.0:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        if config.long_take_profit_pct >= 100.0 or config.short_take_profit_pct >= 100.0:
            raise ValueError("take-profit percent must be below 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd_hist: deque[float] = deque(maxlen=int(config.macd_band_length))
        self._rsi_hist: deque[float] = deque(maxlen=int(config.rsi_sma_length))
        self._close_hist: deque[float] = deque(maxlen=int(config.price_sma_length))
        self._high_hist: deque[float] = deque(maxlen=int(config.fib_lookback))
        self._low_hist: deque[float] = deque(maxlen=int(config.fib_lookback))
        self._macd_line = 0.0
        self._macd_signal = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if risk_hit:
            self._clear_brackets()
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if not is_long and not is_short:
            close = bar.close.as_double()
            if long_sig and not short_sig:
                side = OrderSide.SELL if self.config.reverse else OrderSide.BUY
                self._open(side, close)
            elif short_sig and not long_sig:
                side = OrderSide.BUY if self.config.reverse else OrderSide.SELL
                self._open(side, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without bracket state: rebuild the percent brackets from the actual entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._arm_brackets(long=is_long, entry=entry)
        return self._bracket_hit(high=high, low=low, is_long=is_long)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._arm_brackets(long=side is OrderSide.BUY, entry=close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._clear_brackets()

    def _ready(self) -> bool:
        return (
            self._fast.initialized
            and self._slow.initialized
            and self._signal.initialized
            and self._rsi.initialized
            and len(self._macd_hist) >= self._macd_hist.maxlen
            and len(self._rsi_hist) >= self._rsi_hist.maxlen
            and len(self._close_hist) >= self._close_hist.maxlen
            and len(self._high_hist) >= self._high_hist.maxlen
            and len(self._low_hist) >= self._low_hist.maxlen
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._prev_macd = self._macd_line
        self._prev_signal = self._macd_signal
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if self._fast.initialized and self._slow.initialized:
            self._macd_line = float(self._fast.value) - float(self._slow.value)
            self._signal.update_raw(self._macd_line)
            if self._signal.initialized:
                self._macd_signal = float(self._signal.value)
                self._macd_hist.append(self._macd_line)
        self._rsi.update(close)
        if self._rsi.initialized:
            self._rsi_hist.append(self._rsi.value)
        self._close_hist.append(close)
        self._high_hist.append(high)
        self._low_hist.append(low)
        if trade and self._ready():
            sapust = max(self._macd_hist) * float(self.config.golden_ratio)
            sapalt = min(self._macd_hist) * float(self.config.golden_ratio)
            price_sma = sum(self._close_hist) / len(self._close_hist)
            rsi_sma = sum(self._rsi_hist) / len(self._rsi_hist)
            hi = max(self._high_hist)
            lo = min(self._low_hist)
            fib_level = lo + (hi - lo) * float(self.config.fib_ratio)
            macd_cross_up = _crossed_over(
                self._prev_macd,
                self._prev_signal,
                self._macd_line,
                self._macd_signal,
            )
            macd_cross_down = _crossed_under(
                self._prev_macd,
                self._prev_signal,
                self._macd_line,
                self._macd_signal,
            )
            long_base = (
                macd_cross_up
                and self._macd_line < sapalt
                and close < price_sma
                and self._rsi.value < rsi_sma
                and close < fib_level
            )
            short_base = (
                macd_cross_down
                and self._macd_line > sapust
                and close > price_sma
                and self._rsi.value > rsi_sma
                and close > fib_level
            )
            if self.config.reverse:
                long_sig, short_sig = short_base, long_base
            else:
                long_sig, short_sig = long_base, short_base
        return long_sig, short_sig

    def _arm_brackets(self, *, long: bool, entry: float) -> None:
        if long:
            sl = float(self.config.long_stop_pct) / 100.0
            tp = float(self.config.long_take_profit_pct) / 100.0
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            sl = float(self.config.short_stop_pct) / 100.0
            tp = float(self.config.short_take_profit_pct) / 100.0
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._macd_line = 0.0
        self._macd_signal = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._macd_hist.clear()
        self._rsi_hist.clear()
        self._close_hist.clear()
        self._high_hist.clear()
        self._low_hist.clear()
        self._rsi.reset()
        self._clear_brackets()
        self._exit_pending = False
