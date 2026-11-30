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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "macd-rsi-stochrsi-volume-momentum-flip"


class MacdRsiStochrsiVolumeMomentumFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_midline: PositiveFloat = 50.0
    stoch_rsi_length: PositiveInt = 14
    stoch_rsi_k: PositiveInt = 3
    stoch_rsi_d: PositiveInt = 3
    volume_avg_length: PositiveInt = 14
    volume_threshold: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdRsiStochrsiVolumeMomentumFlip(Strategy):
    """MACD cross with RSI, StochRSI K/D stance, and volume spike entries.

    FMZ index 3904 (Multi-Indicator-Crossover-Volume-Confirmed-Trend-Momentum-Trading-Strategy.md).
    Long on MACD bullish cross with RSI above 50, StochRSI K above D, and volume above
    ``volume_threshold`` times its SMA; short is symmetric. Source ``period: 1d`` maps to
    ``1-DAY-LAST-EXTERNAL``. Pine has no explicit exits (flip on opposite entry).
    The legacy ``notional_fraction`` 0.3
    of account balance maps to ``order_fraction`` 0.3 of ``initial_capital`` at leverage 1.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A reversal closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending. A position
    without a strategy position record (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MacdRsiStochrsiVolumeMomentumFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_rsi_length) + 4)
        self._stoch_hist: deque[float] = deque(maxlen=int(config.stoch_rsi_k) + 4)
        self._stoch_k_hist: deque[float] = deque(maxlen=int(config.stoch_rsi_d) + 4)
        self._volume_sma = SimpleMovingAverage(int(config.volume_avg_length))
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
        long_sig, short_sig = signals if signals is not None else (False, False)
        self._trade(bar, long_sig, short_sig)

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal

        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)

        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        rsi = float(self._rsi.value)
        self._rsi_hist.append(rsi)
        stoch_len = int(self.config.stoch_rsi_length)
        if len(self._rsi_hist) < stoch_len:
            self._prev_macd = macd_line
            self._prev_signal = signal_line
            return None
        window = list(self._rsi_hist)[-stoch_len:]
        lowest = min(window)
        highest = max(window)
        stoch_rsi = 0.0 if highest == lowest else 100.0 * (rsi - lowest) / (highest - lowest)
        self._stoch_hist.append(stoch_rsi)
        k_len = int(self.config.stoch_rsi_k)
        if len(self._stoch_hist) < k_len:
            self._prev_macd = macd_line
            self._prev_signal = signal_line
            return None
        stoch_k = sum(list(self._stoch_hist)[-k_len:]) / k_len
        self._stoch_k_hist.append(stoch_k)
        d_len = int(self.config.stoch_rsi_d)
        if len(self._stoch_k_hist) < d_len:
            self._prev_macd = macd_line
            self._prev_signal = signal_line
            return None
        stoch_d = sum(list(self._stoch_k_hist)[-d_len:]) / d_len

        self._volume_sma.update_raw(volume)
        if not self._volume_sma.initialized:
            self._prev_macd = macd_line
            self._prev_signal = signal_line
            return None
        volume_spike = volume > float(self._volume_sma.value) * float(self.config.volume_threshold)

        long_sig = short_sig = False
        if trade and prev_macd is not None and prev_signal is not None:
            long_sig = (
                _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
                and rsi > float(self.config.rsi_midline)
                and stoch_k > stoch_d
                and volume_spike
            )
            short_sig = (
                _crossed_under(prev_macd, prev_signal, macd_line, signal_line)
                and rsi < float(self.config.rsi_midline)
                and stoch_k < stoch_d
                and volume_spike
            )

        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return (False, False)
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._rsi_hist.clear()
        self._stoch_hist.clear()
        self._stoch_k_hist.clear()
        self._volume_sma.reset()
        self._prev_macd = None
        self._prev_signal = None
        self._exit_pending = False
        self._deferred_entry = None
