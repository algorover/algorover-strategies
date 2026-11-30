from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-rsi-cci-stoch-ma200-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MacdRsiCciStochMa200FlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    cci_length: PositiveInt = 14
    cci_overbought: PositiveFloat = 100.0
    stoch_length: PositiveInt = 14
    stoch_k_smooth: PositiveInt = 3
    ma_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MacdRsiCciStochMa200Flip(Strategy):
    """MACD cross with RSI/CCI/Stoch and SMA200 filter long-short flip.

    FMZ index 5202 (Aggregated-Multi-timeframe-MACD-RSI-CCI-StochRSI-MA-Linear-Trading-Strategy.md).
    Buy on MACD golden cross with RSI below 70, CCI below 100, stoch above stoch-D,
    and close above SMA200; sell on mirrored death cross below SMA200. Closes opposite
    leg on each signal. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Managed runtime contract: one position; openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replaces balance-based
    sizing). An opposite signal closes reduce-only first and the new side opens only in
    ``on_position_closed`` once actually flat with nothing pending. The source has no
    loss exit, so a ``stop_loss_pct`` stop from the actual average fill is checked on
    completed bar lows/highs (restart-safe: read from the cached position); a net
    position without a strategy position record is closed. Every stop exit latches:
    cancel open orders, keep closing reduce-only until actually flat with nothing
    pending; no entry meanwhile.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-first reversal,
    actual-fill stop and exit latch.
    """

    def __init__(self, config: MacdRsiCciStochMa200FlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = max(int(config.ma_length), int(config.macd_slow), int(config.stoch_length)) + 5
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._stoch_history: deque[float] = deque(maxlen=int(config.stoch_k_smooth))
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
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
        close = bar.close.as_double()
        if signals["buy"]:
            if not is_long:
                self._open_or_flip(OrderSide.BUY, close, in_position=is_short)
        elif signals["sell"]:
            if not is_short:
                self._open_or_flip(OrderSide.SELL, close, in_position=is_long)

    def _open_or_flip(self, side: OrderSide, close: float, *, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        if not all(
            [
                self._macd_fast.initialized,
                self._macd_slow.initialized,
                self._rsi.initialized,
            ]
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)

        stoch_len = int(self.config.stoch_length)
        ma_len = int(self.config.ma_length)
        cci_len = int(self.config.cci_length)
        if len(self._highs) < stoch_len or len(self._closes) < ma_len or len(self._closes) < cci_len:
            return None

        highs = list(self._highs)[-stoch_len:]
        lows = list(self._lows)[-stoch_len:]
        highest = max(highs)
        lowest = min(lows)
        if highest == lowest:
            return None
        stoch_value = 100.0 * (close - lowest) / (highest - lowest)
        self._stoch_history.append(stoch_value)
        if len(self._stoch_history) < int(self.config.stoch_k_smooth):
            return None
        stoch_d = sum(self._stoch_history) / len(self._stoch_history)

        closes = list(self._closes)
        ma200 = sum(closes[-ma_len:]) / ma_len
        cci_window = closes[-cci_len:]
        cci_mean = sum(cci_window) / len(cci_window)
        cci_dev = (sum((value - cci_mean) ** 2 for value in cci_window) / len(cci_window)) ** 0.5
        cci_value = (close - cci_mean) / (0.015 * cci_dev) if cci_dev else 0.0
        rsi_value = float(self._rsi.value) * 100.0

        if self._prev_macd is None or self._prev_signal is None:
            self._prev_macd = macd_line
            self._prev_signal = signal_line
            return None

        rsi_ob = float(self.config.rsi_overbought)
        rsi_os = 100.0 - rsi_ob
        cci_ob = float(self.config.cci_overbought)
        cci_os = 100.0 - cci_ob
        buy = (
            _crossed_over(self._prev_macd, self._prev_signal, macd_line, signal_line)
            and rsi_value < rsi_ob
            and cci_value < cci_ob
            and stoch_value > stoch_d
            and close > ma200
        )
        sell = (
            _crossed_under(self._prev_macd, self._prev_signal, macd_line, signal_line)
            and rsi_value > rsi_os
            and cci_value > cci_os
            and stoch_value < stoch_d
            and close < ma200
        )
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return {"buy": False, "sell": False}
        return {"buy": buy, "sell": sell}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._stoch_history.clear()
        self._prev_macd = None
        self._prev_signal = None
        self._exit_pending = False
        self._deferred_entry = None
