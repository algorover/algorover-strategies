from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ma-macd-rising-long"


def is_rising(history: deque[float], loop_back: int) -> bool:
    """Pine IsRising: each older bar is >= the next newer bar in the window."""
    if len(history) < loop_back + 1:
        return False
    values = list(history)
    for n in range(1, loop_back + 1):
        if values[-1 - n] > values[-n]:
            return False
    return True


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class TripleMaMacdRisingLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 120
    sma_length: PositiveInt = 600
    sma_slow_length: PositiveInt = 1200
    macd_fast: PositiveInt = 72
    macd_slow: PositiveInt = 156
    macd_signal: PositiveInt = 42
    stop_loss_pct: PositiveFloat = 5.0
    ema_rising_bars: PositiveInt = 2
    sma_rising_bars: PositiveInt = 3
    sma_slow_rising_bars: PositiveInt = 10
    macd_rising_bars: PositiveInt = 3
    trade_window_start: str = "2020-01-01T00:00:00+00:00"
    trade_window_end: str = "2029-05-14T23:59:59+00:00"
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class TripleMaMacdRisingLong(Strategy):
    """Triple MA plus rising MACD filter long with percent stop.

    FMZ index 4127 (Multi-factor-Moving-Average-Trend-Following-Strategy.md). Long when
    EMA>SMA, SMA<close, and EMA/SMA/slow-SMA/MACD lines are monotonically rising; exit on
    stop or ``crossunder(ema[1], sma[1])``. Source Pine ``period: 10m`` unsupported on
    Binance →     ``1-HOUR-LAST-EXTERNAL``; lengths scaled 10m→1h (×6, incl. MACD 12/26/7→72/156/42).
    Implements Pine ``window()`` trade date filter.

    Changelog 2026-08-18: review — exit uses ``crossunder(ema[1], sma[1])`` (one-bar lag);
    MACD periods rescaled for 10m→1h.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source percent stop now cancels open orders and latches reduce-only closes until flat
    with nothing pending; after a restart it is rebuilt from the actual average fill.
    """

    def __init__(self, config: TripleMaMacdRisingLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._ema_hist: deque[float] = deque(
            maxlen=int(config.sma_slow_rising_bars) + int(config.ema_rising_bars) + 2,
        )
        self._sma_hist: deque[float] = deque(maxlen=int(config.sma_rising_bars) + 2)
        self._sma_slow_hist: deque[float] = deque(maxlen=int(config.sma_slow_rising_bars) + 2)
        self._macd_line_hist: deque[float] = deque(maxlen=int(config.macd_rising_bars) + 2)
        self._position_open = False
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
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
        if not self._in_trade_window(bar):
            return
        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        if in_position and not self._exit_pending and (not self._position_open or self._stop_price <= 0.0):
            # Restart without local stop state: rebuild from the actual average fill.
            entry = self._entry_price()
            if entry is None:
                self._latch_exit(True)
                return
            self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            self._position_open = True
        if self._exit_pending or (in_position and close <= self._stop_price):
            self._position_open = False
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if state is None or self._has_pending():
            return
        if self._position_open and not in_position:
            # The submitted entry never filled (rejected or denied): clear the entry state.
            self._position_open = False
            self._stop_price = 0.0

        if self._position_open and is_long:
            if state["exit_signal"]:
                self.close_all_positions(iid, reduce_only=True)
                self._position_open = False
        elif state["entry_signal"] and not in_position:
            if self._enter(close):
                self._stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
                self._position_open = True

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._position_open = False
            self._stop_price = 0.0

    def _in_trade_window(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return self._window_start <= dt <= self._window_end

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._ema.update_raw(close)
        self._sma.update_raw(close)
        self._sma_slow.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        if not all(
            x.initialized
            for x in (self._ema, self._sma, self._sma_slow, self._macd_fast, self._macd_slow)
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        ema = float(self._ema.value)
        sma = float(self._sma.value)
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

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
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
        self._ema.reset()
        self._sma.reset()
        self._sma_slow.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._ema_hist.clear()
        self._sma_hist.clear()
        self._sma_slow_hist.clear()
        self._macd_line_hist.clear()
        self._position_open = False
        self._stop_price = 0.0
        self._prev_ema = None
        self._prev_sma = None
        self._prev_prev_ema = None
        self._prev_prev_sma = None
        self._exit_pending = False
        self._deferred_entry = None
