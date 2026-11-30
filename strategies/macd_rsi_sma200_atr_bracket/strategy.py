from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _MacdSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)

    @property
    def initialized(self) -> bool:
        return self._signal.initialized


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


STRATEGY_SLUG = "macd-rsi-sma200-atr-bracket"


class MacdRsiSma200AtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_long_max: PositiveFloat = 70.0
    rsi_short_min: PositiveFloat = 30.0
    sma_fast: PositiveInt = 50
    sma_slow: PositiveInt = 200
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.0
    atr_take_profit_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdRsiSma200AtrBracket(Strategy):
    """MACD, RSI, SMA50/200 trend filter with ATR bracket exits.

    FMZ index 3820 (Multi-Factor-Dynamic-Adaptive-Trend-Following-Strategy.md).
    Long when MACD line above signal, RSI below 70, close above SMA50 and SMA50
    above SMA200; short on mirrored legs. ``strategy.exit`` uses 2×ATR stop and
    3×ATR take-profit refreshed each bar from avg entry and current ATR. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17: review refresh ATR brackets each bar per Pine.

    Strategy Refactor V3: the legacy ``notional_fraction`` 0.3 of account balance maps
    to ``order_fraction`` 0.3 of ``initial_capital`` at leverage 1; opening orders go
    only through the shared managed capital-fraction decision with the Runtime
    exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The source ATR bracket (stop/take-profit from the actual average
    entry and the current ATR) is kept as the loss exit; a bracket hit cancels open
    orders and latches reduce-only closing until flat with nothing pending, with no
    entry on that path. A position without a strategy position record or without an
    ATR value (for example after a restart) is closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal and bracket exit latch.
    """

    def __init__(self, config: MacdRsiSma200AtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _MacdSignal(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow))
        self._atr = _WilderAtr(int(config.atr_length))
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
        long_sig, short_sig = signals if signals is not None else (False, False)
        self._trade(bar, long_sig, short_sig)

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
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

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """ATR bracket from the actual average entry; no record or no ATR closes."""
        if self._average_entry() is None or self._last_atr is None or self._last_atr <= 0.0:
            return True
        self._refresh_brackets()
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._macd.update(close)
        self._rsi.update_raw(close)
        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        atr = self._atr.update(high, low, close)
        if (
            not self._macd.initialized
            or not self._rsi.initialized
            or not self._sma_fast.initialized
            or not self._sma_slow.initialized
            or atr is None
        ):
            return None
        if trade:
            self._last_atr = atr
        sma_fast = float(self._sma_fast.value)
        sma_slow = float(self._sma_slow.value)
        rsi_val = float(self._rsi.value)
        long_sig = (
            self._macd.line > self._macd.signal
            and rsi_val < float(self.config.rsi_long_max)
            and close > sma_fast
            and sma_fast > sma_slow
        )
        short_sig = (
            self._macd.line < self._macd.signal
            and rsi_val > float(self.config.rsi_short_min)
            and close < sma_fast
            and sma_fast < sma_slow
        )
        return long_sig, short_sig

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _refresh_brackets(self) -> None:
        avg = self._average_entry()
        atr = self._last_atr
        if avg is None or atr is None or atr <= 0.0:
            self._reset_brackets()
            return
        stop_dist = atr * float(self.config.atr_stop_mult)
        tp_dist = atr * float(self.config.atr_take_profit_mult)
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._stop_price = avg - stop_dist
            self._take_profit_price = avg + tp_dist
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._stop_price = avg + stop_dist
            self._take_profit_price = avg - tp_dist
        else:
            self._reset_brackets()

    def _reset_brackets(self) -> None:
        self._stop_price = self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._macd = _MacdSignal(
            int(self.config.macd_fast),
            int(self.config.macd_slow),
            int(self.config.macd_signal),
        )
        self._rsi = RelativeStrengthIndex(int(self.config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._sma_fast = SimpleMovingAverage(int(self.config.sma_fast))
        self._sma_slow = SimpleMovingAverage(int(self.config.sma_slow))
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._reset_brackets()
        self._last_atr = None
        self._exit_pending = False
        self._deferred_entry = None
