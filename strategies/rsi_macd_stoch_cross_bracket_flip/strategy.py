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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-macd-stoch-cross-bracket-flip"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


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
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self._fast = fast
        self._slow = slow
        self._signal = signal
        self.macd = 0.0
        self.signal_line = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._prev_macd = self.macd
        self._prev_signal = self.signal_line
        self._fast_ema = _ema_next(self._fast_ema, close, self._fast)
        self._slow_ema = _ema_next(self._slow_ema, close, self._slow)
        self.macd = self._fast_ema - self._slow_ema
        self._signal_ema = _ema_next(self._signal_ema, self.macd, self._signal)
        self.signal_line = self._signal_ema
        self.initialized = self._fast_ema is not None and self._slow_ema is not None

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_macd, self._prev_signal, self.macd, self.signal_line)


class RsiMacdStochCrossBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_sma_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stoch_length: PositiveInt = 14
    stoch_sma_length: PositiveInt = 14
    take_profit_pct: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMacdStochCrossBracketFlip(Strategy):
    """RSI/MACD/Stochastic triple cross entries with percent brackets.

    FMZ index 3969 (Multi-Indicator-Divergence-Trading-Strategy-with-Adaptive-Take-Profit-and-Stop-Loss.md).
    Long when RSI crosses its SMA, MACD crosses signal, and Stoch crosses its SMA; short when
    the first two agree but Stoch does not cross. Brackets at 20% TP and 10% SL from entry.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. An opposite signal closes
    the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders.
    The percent take-profit and stop are measured from the actual average entry price
    (``avg_px_open``), so they survive a restart; a position without a strategy record is
    closed. A bracket hit cancels open orders and latches reduce-only closes until actually
    flat with nothing pending.
    """

    def __init__(self, config: RsiMacdStochCrossBracketFlipConfig) -> None:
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
        self._rsi_history: deque[float] = deque(maxlen=int(config.rsi_sma_length))
        self._macd = _MacdEmaSignal(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        hist = max(int(config.stoch_length), int(config.stoch_sma_length)) + 2
        self._highs: deque[float] = deque(maxlen=hist)
        self._lows: deque[float] = deque(maxlen=hist)
        self._stoch_history: deque[float] = deque(maxlen=int(config.stoch_sma_length))
        self._prev_rsi = 0.0
        self._prev_rsi_sma = 0.0
        self._prev_stoch = 0.0
        self._prev_stoch_sma = 0.0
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(high, low, is_long=is_long)

        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _stoch_value(self, close: float) -> float | None:
        if len(self._highs) < self._highs.maxlen or len(self._lows) < self._lows.maxlen:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        if highest == lowest:
            return None
        return 100.0 * (close - lowest) / (highest - lowest)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._rsi.update(close)
        if not self._rsi.initialized:
            return None
        self._macd.update(close)
        if not self._macd.initialized:
            return None
        stoch = self._stoch_value(close)
        if stoch is None:
            return None
        self._rsi_history.append(self._rsi.value)
        self._stoch_history.append(stoch)
        if len(self._rsi_history) < self.config.rsi_sma_length:
            return None
        if len(self._stoch_history) < self.config.stoch_sma_length:
            return None

        rsi_sma = sum(self._rsi_history) / len(self._rsi_history)
        stoch_sma = sum(self._stoch_history) / len(self._stoch_history)
        rsi_div = _crossed_over(self._prev_rsi, self._prev_rsi_sma, self._rsi.value, rsi_sma)
        macd_div = self._macd.bullish_cross()
        stoch_div = _crossed_over(self._prev_stoch, self._prev_stoch_sma, stoch, stoch_sma)

        self._prev_rsi = self._rsi.value
        self._prev_rsi_sma = rsi_sma
        self._prev_stoch = stoch
        self._prev_stoch_sma = stoch_sma

        buy_sig = rsi_div and macd_div and stoch_div
        sell_sig = rsi_div and macd_div and not stoch_div
        if not trade:
            return buy_sig, sell_sig
        return buy_sig, sell_sig

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent take-profit / stop from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return high * 100.0 >= entry * (100.0 + tp) or low * 100.0 <= entry * (100.0 - sl)
        return low * 100.0 <= entry * (100.0 - tp) or high * 100.0 >= entry * (100.0 + sl)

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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._rsi_history.clear()
        self._stoch_history.clear()
        self._highs.clear()
        self._lows.clear()
        self._exit_pending = False
        self._deferred_entry = None
