from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


STRATEGY_SLUG = "ema-cci-dual-rsi-cross"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 1.0 / period
    return alpha * value + (1.0 - alpha) * prev


def pine_rsi(close: float, prev_close: float | None, up_rma: float | None, down_rma: float | None, period: int) -> tuple[float, float | None, float | None]:
    change = close - prev_close if prev_close is not None else 0.0
    up = rma_next(up_rma, max(change, 0.0), period)
    down = rma_next(down_rma, -min(change, 0.0), period)
    if down == 0.0:
        rsi = 100.0
    elif up == 0.0:
        rsi = 0.0
    else:
        rsi = 100.0 - (100.0 / (1.0 + up / down))
    return rsi, up, down


def cci_from_window(values: deque[float]) -> float:
    window = list(values)
    average = fmean(window)
    mean_dev = fmean(abs(v - average) for v in window)
    if mean_dev <= 1e-12:
        return 0.0
    return (window[-1] - average) / (0.015 * mean_dev)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaCciDualRsiCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema: PositiveInt = 9
    slow_ema: PositiveInt = 20
    cci_length: PositiveInt = 20
    rsi_fast: PositiveInt = 9
    rsi_slow: PositiveInt = 20
    trail_loss: PositiveFloat = 0.5
    cci_long_threshold: PositiveFloat = 100.0
    cci_short_threshold: float = 100.0
    use_session_filter: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCciDualRsiCross(Strategy):
    """EMA trend with CCI gate, dual RSI cross entries, and ratchet trail exit.

    FMZ index 3185 (The-Dual-Quant-Trading-System.md). Bull/Bear from fast vs slow
    EMA (not crossover). Long on Bull, CCI > 100, RSI fast crossing above slow;
    short on Bear, CCI < 100, RSI fast crossing below slow. Trail stop ratchets
    with trend side; session filter disabled for 24/7 crypto (Pine used 0930-1545).
    Trail distance is absolute price offset per Pine ``Trail Loss($)``. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Changelog 2026-08-13: process
    entries before exits so same-bar stop-out does not re-enter like Pine.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. Because the close-relative trail resets when the EMA stance
    flips, an added ``stop_loss_pct`` loss exit from the actual average entry price is
    checked on completed bars; it cancels open orders and latches reduce-only closing
    until flat with nothing pending. A net position without a strategy position record
    (e.g. after a restart) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    added stop from the actual fill and exit latch.
    """

    def __init__(self, config: EmaCciDualRsiCrossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.trail_loss < 0.0001:
            raise ValueError("trail_loss must be at least 0.0001")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(config.fast_ema)
        self._slow_ema = ExponentialMovingAverage(config.slow_ema)
        self._cci_window: deque[float] = deque(maxlen=int(config.cci_length))
        self._prev_close: float | None = None
        self._rsi1_up: float | None = None
        self._rsi1_down: float | None = None
        self._rsi2_up: float | None = None
        self._rsi2_down: float | None = None
        self._prev_rsi1: float | None = None
        self._prev_rsi2: float | None = None
        self._long_stop: float = 0.0
        self._short_stop: float = 999999.0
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
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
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
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        side = None
        if state["long"] and not is_long:
            side = OrderSide.BUY
        elif state["short"] and not is_short:
            side = OrderSide.SELL
        if side is not None:
            if in_position:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (side, close)
                self.close_all_positions(trade_id, reduce_only=True)
            else:
                self._enter(side, close)
            return

        valid = state["valid_session"]
        if is_long and (close < self._long_stop or not valid):
            self.close_all_positions(trade_id, reduce_only=True)
        if is_short and (close > self._short_stop or not valid):
            self.close_all_positions(trade_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._cci_window.append(hlc3)

        if not self._fast_ema.initialized or len(self._cci_window) < int(self.config.cci_length):
            self._prev_close = close
            return None

        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        bull = fast > slow
        bear = fast < slow
        cci = cci_from_window(self._cci_window)

        rsi1, self._rsi1_up, self._rsi1_down = pine_rsi(
            close, self._prev_close, self._rsi1_up, self._rsi1_down, int(self.config.rsi_fast),
        )
        rsi2, self._rsi2_up, self._rsi2_down = pine_rsi(
            close, self._prev_close, self._rsi2_up, self._rsi2_down, int(self.config.rsi_slow),
        )
        prev_rsi1 = self._prev_rsi1
        prev_rsi2 = self._prev_rsi2
        self._prev_close = close
        self._prev_rsi1 = rsi1
        self._prev_rsi2 = rsi2

        if prev_rsi1 is None or prev_rsi2 is None:
            return None

        if bull:
            stop_value = close - float(self.config.trail_loss)
            self._long_stop = max(stop_value, self._long_stop)
        else:
            self._long_stop = 0.0
        if bear:
            stop_value = close + float(self.config.trail_loss)
            self._short_stop = min(stop_value, self._short_stop)
        else:
            self._short_stop = 999999.0

        valid_session = True
        if self.config.use_session_filter:
            valid_session = False

        if not trade:
            return None

        long_cross = crossed_over(prev_rsi1, prev_rsi2, rsi1, rsi2)
        short_cross = crossed_under(prev_rsi1, prev_rsi2, rsi1, rsi2)
        long_signal = bull and cci > float(self.config.cci_long_threshold) and long_cross and valid_session
        short_signal = (
            bear
            and cci < float(self.config.cci_short_threshold)
            and short_cross
            and valid_session
        )
        return {
            "long": long_signal,
            "short": short_signal,
            "valid_session": valid_session,
        }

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
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._cci_window.clear()
        self._prev_close = None
        self._rsi1_up = None
        self._rsi1_down = None
        self._rsi2_up = None
        self._rsi2_down = None
        self._prev_rsi1 = None
        self._prev_rsi2 = None
        self._long_stop = 0.0
        self._short_stop = 999999.0
        self._exit_pending = False
        self._deferred_entry = None
