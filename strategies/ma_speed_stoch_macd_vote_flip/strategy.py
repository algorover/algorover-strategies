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


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _sma_window(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    return sum(window) / period


def _stochastic_k(
    highs: tuple[float, ...],
    lows: tuple[float, ...],
    close: float,
) -> float | None:
    if not highs:
        return None
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return 50.0
    return 100.0 * (close - lowest) / (highest - lowest)


STRATEGY_SLUG = "ma-speed-stoch-macd-vote-flip"


class MaSpeedStochMacdVoteFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    avg_length: PositiveInt = 50
    roc_length: PositiveInt = 1
    avg_roc_length: PositiveInt = 10
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    stoch_overbought: PositiveFloat = 80.0
    stoch_oversold: PositiveFloat = 20.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_avg_length: PositiveInt = 9
    vote_threshold: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaSpeedStochMacdVoteFlip(Strategy):
    """MA speed, stochastic, and MACD slope vote flip.

    FMZ index 3955 (多指标组合趋势跟踪策略Multi-Indicator-Trend-Tracking-Strategy.md).
    Long when at least two of MA-speed ROC, stochastic zone, and MACD EMA slope agree
    bullish; short when two agree bearish. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-18: ROC now applied to SMA series (``ta.roc(avg, roc_len)``), not raw close.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy
    ``notional_fraction`` 0.30 maps to ``order_fraction`` 0.30 at venue leverage 1).
    An opposite vote closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending. A
    position without a strategy position record (for example after a restart) is
    closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MaSpeedStochMacdVoteFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = max(
            int(config.avg_length),
            int(config.stoch_length),
            int(config.macd_slow_length),
        ) + 20
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=int(config.stoch_length))
        self._lows: deque[float] = deque(maxlen=int(config.stoch_length))
        self._avg_closes: deque[float] = deque(maxlen=int(config.avg_length))
        self._avg_sma_hist: deque[float] = deque(maxlen=int(config.avg_length) + int(config.roc_length) + 2)
        self._roc_hist: deque[float] = deque(maxlen=int(config.avg_roc_length))
        self._stoch_raw: deque[float] = deque(maxlen=int(config.smooth_k))
        self._macd_fast_ema: float | None = None
        self._macd_slow_ema: float | None = None
        self._macd_avg_ema: float | None = None
        self._prev_macd_avg: float | None = None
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)

        avg_len = int(self.config.avg_length)
        self._avg_closes.append(close)
        avg_sma = _sma_window(self._avg_closes, avg_len)
        if avg_sma is None:
            return None

        self._avg_sma_hist.append(avg_sma)
        roc_len = int(self.config.roc_length)
        if len(self._avg_sma_hist) <= roc_len:
            return None
        avg_ago = list(self._avg_sma_hist)[-1 - roc_len]
        roc = 0.0 if avg_ago == 0.0 else 100.0 * (avg_sma - avg_ago) / avg_ago
        self._roc_hist.append(roc)
        avg_roc = _sma_window(self._roc_hist, int(self.config.avg_roc_length))
        if avg_roc is None:
            return None
        avg_roc_signal = 1 if avg_roc > 0.0 else -1 if avg_roc < 0.0 else 0

        stoch_len = int(self.config.stoch_length)
        if len(self._highs) < stoch_len:
            return None
        highs_w = tuple(list(self._highs)[-stoch_len:])
        lows_w = tuple(list(self._lows)[-stoch_len:])
        stoch_raw = _stochastic_k(highs_w, lows_w, close)
        if stoch_raw is None:
            return None
        self._stoch_raw.append(stoch_raw)
        stoch_k = _sma_window(self._stoch_raw, int(self.config.smooth_k))
        if stoch_k is None:
            return None
        ob = float(self.config.stoch_overbought)
        os = float(self.config.stoch_oversold)
        stoch_signal = 1 if stoch_k <= os else -1 if stoch_k >= ob else 0

        self._macd_fast_ema = _ema_next(
            self._macd_fast_ema,
            close,
            int(self.config.macd_fast_length),
        )
        self._macd_slow_ema = _ema_next(
            self._macd_slow_ema,
            close,
            int(self.config.macd_slow_length),
        )
        if self._macd_fast_ema is None or self._macd_slow_ema is None:
            return None
        macd_line = self._macd_fast_ema - self._macd_slow_ema
        prev_avg = self._prev_macd_avg
        self._macd_avg_ema = _ema_next(self._macd_avg_ema, macd_line, int(self.config.macd_avg_length))
        if self._macd_avg_ema is None:
            return None
        macd_signal = 0
        if prev_avg is not None:
            if self._macd_avg_ema > prev_avg:
                macd_signal = 1
            elif self._macd_avg_ema < prev_avg:
                macd_signal = -1
        self._prev_macd_avg = self._macd_avg_ema

        long_count = 0
        short_count = 0
        if macd_signal == 1:
            long_count += 1
        elif macd_signal == -1:
            short_count += 1
        if stoch_signal == 1:
            long_count += 1
        elif stoch_signal == -1:
            short_count += 1
        if avg_roc_signal == 1:
            long_count += 1
        elif avg_roc_signal == -1:
            short_count += 1

        threshold = int(self.config.vote_threshold)
        if not trade:
            return None
        return long_count >= threshold, short_count >= threshold

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._avg_closes.clear()
        self._avg_sma_hist.clear()
        self._roc_hist.clear()
        self._stoch_raw.clear()
        self._macd_fast_ema = None
        self._macd_slow_ema = None
        self._macd_avg_ema = None
        self._prev_macd_avg = None
        self._exit_pending = False
        self._deferred_entry = None
