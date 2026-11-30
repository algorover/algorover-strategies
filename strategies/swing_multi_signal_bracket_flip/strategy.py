from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, SimpleMovingAverage
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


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


STRATEGY_SLUG = "swing-multi-signal-bracket-flip"


class SwingMultiSignalBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_fast_ma: PositiveInt = 50
    trend_slow_ma: PositiveInt = 200
    breakout_lookback: PositiveInt = 50
    bb_length: PositiveInt = 20
    bb_std_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 20
    atr_mult: PositiveFloat = 1.5
    scalp_change_pct: PositiveFloat = 0.001
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class SwingMultiSignalBracketFlip(Strategy):
    """Multi-signal swing entries: trend, breakout, volatility, price action, scalp.

    FMZ index 4102 (Multi-Timeframe-Gold-Reversal-Tracking-Strategy.md). Executable Pine
    ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. Ports only ``strategy.entry`` legs:
    trend MA/RSI/MACD, rolling high/low breakout (gold 1500/1400 → lookback extremes),
    ATR volatility band, pin/engulf price action, and percent scalp change. Unused Pine
    legs (MA cross, BB breakout-only, fib) omitted. Source TF 2h (no remap).
    2026-08-18 review: price-action ``pinBar or engulfing and close>open`` keeps Pine
    ``and``/``or`` precedence; engulfing uses ``close[1] > open`` (prior close vs
    current open).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a signal bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SwingMultiSignalBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.breakout_lookback)
        self._highs: deque[float] = deque(maxlen=lb + 1)
        self._lows: deque[float] = deque(maxlen=lb + 1)
        self._closes: deque[float] = deque(maxlen=lb + 1)
        self._opens: deque[float] = deque(maxlen=3)
        self._fast_ma = SimpleMovingAverage(int(config.trend_fast_ma))
        self._slow_ma = SimpleMovingAverage(int(config.trend_slow_ma))
        self._rsi = RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._bb_sma = SimpleMovingAverage(int(config.bb_length))
        self._bb_closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        if buy and not is_long:
            side = OrderSide.BUY
        elif sell and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)
        self._opens.append(open_price)
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        macd_line = 0.0
        signal_line = 0.0
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
            if self._macd_signal.initialized:
                signal_line = float(self._macd_signal.value)
        self._bb_closes.append(close)
        self._bb_sma.update_raw(close)
        self._atr.update(high, low, close)

        long_sig = short_sig = False
        if not trade or not self._fast_ma.initialized or not self._slow_ma.initialized:
            self._prev_fast = float(self._fast_ma.value) if self._fast_ma.initialized else None
            self._prev_slow = float(self._slow_ma.value) if self._slow_ma.initialized else None
            self._prev_close = close
            return long_sig, short_sig

        fast = float(self._fast_ma.value)
        slow = float(self._slow_ma.value)
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        rsi_val = float(self._rsi.value) * 100.0 if self._rsi.initialized else 50.0
        macd_div = macd_line - signal_line
        trend_up = (
            prev_fast is not None
            and prev_slow is not None
            and fast > slow
            and prev_fast <= prev_slow
            and rsi_val > 50.0
            and macd_line > 0.0
            and macd_div > 0.0
        )
        trend_down = (
            prev_fast is not None
            and prev_slow is not None
            and fast < slow
            and prev_fast >= prev_slow
            and rsi_val < 50.0
            and macd_line < 0.0
            and macd_div < 0.0
        )

        lb = int(self.config.breakout_lookback)
        if len(prev_highs) >= lb:
            resistance = max(prev_highs[-lb:])
            support = min(prev_lows[-lb:])
        else:
            resistance = high
            support = low
        breakout_up = (
            self._prev_close is not None
            and close > resistance
            and self._prev_close <= resistance
        )
        breakout_down = (
            self._prev_close is not None
            and close < support
            and self._prev_close >= support
        )

        vol_up = vol_down = False
        if self._bb_sma.initialized and self._atr.value is not None:
            sma20 = float(self._bb_sma.value)
            band = float(self.config.atr_mult) * self._atr.value
            vol_up = close > sma20 + band
            vol_down = close < sma20 - band

        pin_bar = len(self._opens) >= 2 and close < open_price and low < self._closes[-2] and close > self._opens[-2]
        engulf = (
            len(self._opens) >= 3
            and close < open_price
            and self._closes[-2] > open_price
            and self._closes[-3] > self._opens[-2]
            and close > self._opens[-3]
        )
        price_long = pin_bar or (engulf and close > open_price)
        price_short = pin_bar or (engulf and close < open_price)

        scalp_chg = float(self.config.scalp_change_pct)
        scalp_long = self._prev_close is not None and (close - self._prev_close) / self._prev_close > scalp_chg
        scalp_short = self._prev_close is not None and (close - self._prev_close) / self._prev_close < -scalp_chg

        long_sig = trend_up or breakout_up or vol_up or price_long or scalp_long
        short_sig = trend_down or breakout_down or vol_down or price_short or scalp_short

        self._prev_fast = fast
        self._prev_slow = slow
        self._prev_close = close
        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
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
