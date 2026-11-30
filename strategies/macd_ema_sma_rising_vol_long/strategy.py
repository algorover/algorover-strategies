from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-ema-sma-rising-vol-long"


def is_rising(history: deque[float], loop_back: int) -> bool:
    """Pine ``rising(series, length)``: monotonic increase over loop_back bars."""
    if len(history) < loop_back + 1:
        return False
    values = list(history)
    for n in range(1, loop_back + 1):
        if values[-1 - n] > values[-n]:
            return False
    return True


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MacdEmaSmaRisingVolLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    sma_length: PositiveInt = 100
    sma_slow_length: PositiveInt = 200
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 7
    atr_length: PositiveInt = 14
    max_volatility_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.5
    ema_rising_bars: PositiveInt = 2
    sma_rising_bars: PositiveInt = 3
    sma_slow_rising_bars: PositiveInt = 10
    macd_rising_bars: PositiveInt = 3
    trade_window_start: str = "2019-01-01T00:00:00+00:00"
    trade_window_end: str = "2099-12-31T23:59:59+00:00"
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class MacdEmaSmaRisingVolLong(Strategy):
    """Rising EMA/SMA/MACD long with ATR volatility cap and percent stop.

    FMZ index 4798 (比特币和以太坊多头趋势策略BTC-and-ETH-Long-Trend-Strategy.md).
    Long when ATR/close volatility is below 2%, EMA>SMA, SMA<close, and EMA/SMA/slow-SMA/
    MACD lines are monotonically rising; exit on stop or ``crossunder(ema[1], sma[1])``.
    Pine comment recommends 2h for BTC/ETH → ``2-HOUR-LAST-EXTERNAL``. Implements Pine
    ``window()`` date filter on entries.

    Managed runtime: the long entry goes only through the shared capital-fraction
    decision with the Runtime exposure snapshot, only when flat with no pending
    orders; ``_position_open`` is set only when the entry order is actually submitted.
    The source ``stop_loss_pct`` stop is kept (bar close at or below the entry
    reference price minus the percentage) and runs before the pending-order gate and
    outside the trade window; it cancels open orders and closes reduce-only, latched
    until flat with nothing pending. After a restart an open long without recorded
    stop state rebuilds the stop from the actual average entry price; a net position
    without a strategy position record, or any short, is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, restart
    stop rebuild from avg_px_open.
    """

    def __init__(self, config: MacdEmaSmaRisingVolLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._ema_hist: deque[float] = deque(maxlen=int(config.ema_rising_bars) + 2)
        self._sma_hist: deque[float] = deque(maxlen=int(config.sma_rising_bars) + 2)
        self._sma_slow_hist: deque[float] = deque(maxlen=int(config.sma_slow_rising_bars) + 2)
        self._macd_line_hist: deque[float] = deque(maxlen=int(config.macd_rising_bars) + 2)
        self._position_open = False
        self._stop_anchor: float | None = None
        self._exit_pending = False
        self._prev_ema: float | None = None
        self._prev_sma: float | None = None
        self._prev_prev_ema: float | None = None
        self._prev_prev_sma: float | None = None
        self._window_start = datetime.fromisoformat(config.trade_window_start)
        self._window_end = datetime.fromisoformat(config.trade_window_end)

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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if is_long and self._stop_anchor is None:
            # Restart (or lost state): rebuild the stop from the actual average entry.
            self._stop_anchor = self._avg_entry()
            self._position_open = self._stop_anchor is not None
        orphan = is_short or (is_long and self._stop_anchor is None)
        stop_hit = is_long and self._stop_anchor is not None and (
            close * 100.0 <= self._stop_anchor * (100.0 - float(self.config.stop_loss_pct))
        )
        if self._exit_pending or orphan or stop_hit:
            self._position_open = False
            self._stop_anchor = None
            if self._latch_exit(in_position):
                return
            is_long = False
        if state is None or self._has_pending():
            return

        if is_long:
            if state["exit_signal"]:
                self.close_all_positions(trade_id, reduce_only=True)
                self._position_open = False
                self._stop_anchor = None
        elif self._position_open:
            # Flat with nothing pending: the recorded position no longer exists.
            self._position_open = False
            self._stop_anchor = None
        elif state["entry_signal"] and self._in_trade_window(bar):
            if self._enter(close):
                self._stop_anchor = close
                self._position_open = True

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _in_trade_window(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return self._window_start <= dt <= self._window_end

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        self._ema.update_raw(close)
        self._sma.update_raw(close)
        self._sma_slow.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._atr.update_raw(high, low, close)

        if not all(
            x.initialized
            for x in (self._ema, self._sma, self._sma_slow, self._macd_fast, self._macd_slow, self._atr)
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        ema = float(self._ema.value)
        sma = float(self._sma.value)
        atr_val = float(self._atr.value)
        volatility_pct = (atr_val / close) * 100.0 if close > 0.0 else 0.0

        self._ema_hist.append(ema)
        self._sma_hist.append(sma)
        self._sma_slow_hist.append(float(self._sma_slow.value))
        self._macd_line_hist.append(macd_line)

        prev_ema = self._prev_ema
        prev_sma = self._prev_sma
        prev_prev_ema = self._prev_prev_ema
        prev_prev_sma = self._prev_prev_sma

        entry = False
        exit_sig = False
        if trade:
            rising_ok = (
                is_rising(self._ema_hist, int(self.config.ema_rising_bars))
                and is_rising(self._sma_hist, int(self.config.sma_rising_bars))
                and is_rising(self._sma_slow_hist, int(self.config.sma_slow_rising_bars))
                and is_rising(self._macd_line_hist, int(self.config.macd_rising_bars))
            )
            entry = (
                not self._position_open
                and volatility_pct < float(self.config.max_volatility_pct)
                and rising_ok
                and ema > sma
                and sma < close
            )
            if (
                prev_prev_ema is not None
                and prev_prev_sma is not None
                and prev_ema is not None
                and prev_sma is not None
            ):
                exit_sig = crossed_under(prev_prev_ema, prev_prev_sma, prev_ema, prev_sma)

        self._prev_prev_ema = prev_ema
        self._prev_prev_sma = prev_sma
        self._prev_ema = ema
        self._prev_sma = sma

        if not trade:
            return None
        return {"entry_signal": entry, "exit_signal": exit_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._sma.reset()
        self._sma_slow.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._atr.reset()
        self._ema_hist.clear()
        self._sma_hist.clear()
        self._sma_slow_hist.clear()
        self._macd_line_hist.clear()
        self._position_open = False
        self._stop_anchor = None
        self._exit_pending = False
        self._prev_ema = None
        self._prev_sma = None
        self._prev_prev_ema = None
        self._prev_prev_sma = None
