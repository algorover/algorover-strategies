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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-ema-vwap-atr-flip"


STOP_FRACTION_MIN = 1e-06
STOP_FRACTION_MAX = 0.99


def _validate_managed(config) -> None:
    """Reject configurations that break the static V3 sizing invariants."""
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction must not exceed max_total_exposure_fraction")


def _validate_stop(value: float, name: str) -> None:
    """Stop cushions are price fractions (not percents) in this port."""
    if not STOP_FRACTION_MIN <= float(value) <= STOP_FRACTION_MAX:
        raise ValueError(f"{name} must be within [{STOP_FRACTION_MIN}, {STOP_FRACTION_MAX}]")


class PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
            return
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value

    def reset(self) -> None:
        self.value = None


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def any_cross(history_a: deque[float], history_b: deque[float], lookback: int) -> bool:
    if len(history_a) < lookback + 1 or len(history_b) < lookback + 1:
        return False
    a_vals = list(history_a)[-lookback - 1 :]
    b_vals = list(history_b)[-lookback - 1 :]
    for idx in range(1, len(a_vals)):
        if crossed_over(a_vals[idx - 1], b_vals[idx - 1], a_vals[idx], b_vals[idx]):
            return True
        if crossed_under(a_vals[idx - 1], b_vals[idx - 1], a_vals[idx], b_vals[idx]):
            return True
    return False


class MacdEmaVwapAtrFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_smooth_period: PositiveInt = 7
    vwap_ema_period: PositiveInt = 7
    atr_period: PositiveInt = 13
    atr_multiplier: PositiveFloat = 2.0
    stop_loss_long_adjust_pct: PositiveFloat = 0.000346
    stop_loss_short_adjust_pct: PositiveFloat = 0.000251
    initial_stop_long_pct: PositiveFloat = 0.000079
    initial_stop_short_pct: PositiveFloat = 0.000016
    fast_length: PositiveInt = 1
    med_length: PositiveInt = 4
    slow_length: PositiveInt = 24
    signal_length: PositiveInt = 8
    atr_signal_period: PositiveInt = 2
    atr_signal_fine_tune: PositiveFloat = 0.986
    volume_check_long: PositiveFloat = 16.0
    volume_check_short: PositiveFloat = 42.0
    macd_cross_lookback: PositiveInt = 14
    price_cross_lookback: PositiveInt = 11
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.46


class MacdEmaVwapAtrFlip(Strategy):
    """EMA/VWAP ATR trail direction with MACD-volume entry flip.

    FMZ index 3301 (Auto-Trading-Strategy-Based-on-Multiple-Indicators-and-Dynamic-Stop-Loss.md).
    Ports executable ``dir`` ATR-ratchet stops, MACD triple (fast/med/slow) crosses, session VWAP
    EMA tuning, and volume gates. Pine absolute stop cushions ``StopLoss_*_Adjust`` and
    ``StopLoss_Initial_*`` converted to ``_pct`` of price (B-class). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Multi-bar ``cross(...)`` OR trees use bounded lookback windows.
    Review 2026-08-14: ``StopLoss_*_Adjust`` / ``StopLoss_Initial_*`` absolute points → ``_pct``
    at ~63k BTC (22/16/5/1 USDT ÷ price).

    Managed runtime contract (Strategy Refactor V3): one netting position. Openings
    are sized by the shared capital-fraction decision with the Runtime exposure
    snapshot (no account-balance reads); the initial stop is recorded only for a
    submitted entry. A signal against an open position closes reduce-only first and
    opens the new side only once ``on_position_closed`` proves the account flat with
    nothing pending (same bar only). The initial stop cancels open orders and latches
    reduce-only closes until actually flat. After a restart a missing stop is rebuilt
    from ``avg_px_open``; a position without a strategy record is closed via the latch.
    """

    def __init__(self, config: MacdEmaVwapAtrFlipConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        for name in (
            "stop_loss_long_adjust_pct",
            "stop_loss_short_adjust_pct",
            "initial_stop_long_pct",
            "initial_stop_short_pct",
        ):
            _validate_stop(getattr(config, name), name)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._st_ema = PineEma(int(config.ema_smooth_period))
        self._st_vwap = PineEma(int(config.vwap_ema_period))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._atr_signal = AverageTrueRange(int(config.atr_signal_period), ma_type=MovingAverageType.WILDER)
        self._fast = PineEma(int(config.fast_length))
        self._med = PineEma(int(config.med_length))
        self._slow = PineEma(int(config.slow_length))
        lookback = int(config.macd_cross_lookback) + 2
        self._macd_hist: deque[float] = deque(maxlen=lookback)
        self._signal_hist: deque[float] = deque(maxlen=lookback)
        self._fmacd_hist: deque[float] = deque(maxlen=lookback)
        self._fsignal_hist: deque[float] = deque(maxlen=lookback)
        self._smacd_hist: deque[float] = deque(maxlen=lookback)
        self._ssignal_hist: deque[float] = deque(maxlen=lookback)
        self._close_hist: deque[float] = deque(maxlen=int(config.price_cross_lookback) + 2)
        self._open_hist: deque[float] = deque(maxlen=int(config.price_cross_lookback) + 2)
        self._tol_hist: deque[float] = deque(maxlen=int(config.price_cross_lookback) + 2)
        self._dir_hist: deque[int] = deque(maxlen=6)
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._prev_long_stop: float | None = None
        self._prev_short_stop: float | None = None
        self._dir = 1
        self._prev_fsignal: float | None = None
        self._stop_price: float | None = None
        self._prev_close_for_dir: float | None = None
        self._signal_ema = PineEma(int(config.signal_length))
        self._fsignal_ema = PineEma(int(config.signal_length))
        self._ssignal_ema = PineEma(int(config.signal_length))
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

        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if not self._ensure_stop(is_long=is_long) or (
                (is_long and bar.low.as_double() <= self._stop_price)
                or (is_short and bar.high.as_double() >= self._stop_price)
            ):
                self._stop_price = None
                self._latch_exit()
                return

        if signals is None:
            return
        long_entry, short_entry = signals
        if long_entry and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
        if self._session_date != ts:
            self._session_date = ts
            self._session_pv = 0.0
            self._session_volume = 0.0
        typical = (high + low + close) / 3.0
        self._session_pv += typical * volume
        self._session_volume += volume
        vwap = self._session_pv / self._session_volume if self._session_volume else close

        self._st_ema.update(close)
        self._st_vwap.update(vwap)
        self._atr.handle_bar(bar)
        self._atr_signal.handle_bar(bar)
        self._fast.update(close)
        self._med.update(close)
        self._slow.update(close)

        if (
            not self._st_ema.initialized
            or not self._st_vwap.initialized
            or not self._atr.initialized
            or not self._atr_signal.initialized
            or not self._fast.initialized
            or not self._med.initialized
            or not self._slow.initialized
        ):
            return None

        st_ema = float(self._st_ema.value)
        st_vwap = float(self._st_vwap.value)
        atr_val = float(self.config.atr_multiplier) * float(self._atr.value)
        tuning = 0.0
        long_stop = (
            st_ema
            - atr_val
            - tuning
            - st_ema * float(self.config.stop_loss_long_adjust_pct)
        )
        short_stop = (
            st_ema
            + atr_val
            - tuning
            + st_ema * float(self.config.stop_loss_short_adjust_pct)
        )

        prev_long = self._prev_long_stop if self._prev_long_stop is not None else long_stop
        prev_short = self._prev_short_stop if self._prev_short_stop is not None else short_stop
        if self._prev_close_for_dir is not None and self._prev_close_for_dir > prev_long:
            long_stop = max(long_stop, prev_long)
        if self._prev_close_for_dir is not None and self._prev_close_for_dir < prev_short:
            short_stop = min(short_stop, prev_short)

        prev_dir = self._dir
        if prev_dir == -1 and close > prev_short:
            self._dir = 1
        elif prev_dir == 1 and close < prev_long:
            self._dir = -1
        self._dir_hist.append(self._dir)

        fast = float(self._fast.value)
        med = float(self._med.value)
        slow = float(self._slow.value)
        macd = fast - slow
        fmacd = fast - med
        smacd = slow - med
        self._signal_ema.update(macd)
        self._fsignal_ema.update(fmacd)
        self._ssignal_ema.update(smacd)
        if not self._signal_ema.initialized or not self._fsignal_ema.initialized or not self._ssignal_ema.initialized:
            self._prev_long_stop = long_stop
            self._prev_short_stop = short_stop
            self._prev_close_for_dir = close
            return None

        signal = float(self._signal_ema.value)
        fsignal = float(self._fsignal_ema.value)
        ssignal = float(self._ssignal_ema.value)

        self._macd_hist.append(macd)
        self._signal_hist.append(signal)
        self._fmacd_hist.append(fmacd)
        self._fsignal_hist.append(fsignal)
        self._smacd_hist.append(smacd)
        self._ssignal_hist.append(ssignal)

        tol = float(self._atr_signal.value) * float(self.config.atr_signal_fine_tune)
        self._close_hist.append(close)
        self._open_hist.append(open_)
        self._tol_hist.append(tol)

        long_entry = short_entry = False
        if trade:
            macd_cross = any_cross(self._signal_hist, self._macd_hist, int(self.config.macd_cross_lookback))
            macd_cross = macd_cross or any_cross(self._fmacd_hist, self._macd_hist, int(self.config.macd_cross_lookback))
            macd_cross = macd_cross or any_cross(self._fsignal_hist, self._fmacd_hist, int(self.config.macd_cross_lookback))
            macd_cross = macd_cross or any_cross(self._fmacd_hist, self._smacd_hist, int(self.config.macd_cross_lookback))

            price_cross = self._any_open_tol_cross(self._close_hist, self._open_hist, self._tol_hist, up=True)
            ssignal_rise = self._prev_fsignal is not None and fsignal <= self._prev_fsignal
            slow_cross = any_cross(self._ssignal_hist, self._smacd_hist, 3) and (
                len(self._ssignal_hist) >= 2 and self._ssignal_hist[-1] > self._ssignal_hist[-2]
            )

            long_entry = (
                not self.portfolio.is_net_long(self.config.instrument_id)
                and ssignal_rise
                and volume > float(self.config.volume_check_long)
                and (macd_cross or price_cross or slow_cross)
            )

            dir_flip = (
                len(self._dir_hist) >= 5
                and list(self._dir_hist)[-1] == -1
                and list(self._dir_hist)[-2] == 1
                and list(self._dir_hist)[-3] == 1
                and list(self._dir_hist)[-4] == 1
                and list(self._dir_hist)[-5] == 1
            )
            fsignal_fall = self._prev_fsignal is not None and fsignal >= self._prev_fsignal
            bear_price = self._any_open_tol_cross(self._close_hist, self._open_hist, self._tol_hist, up=False)
            short_entry = (
                dir_flip
                and not self.portfolio.is_net_short(self.config.instrument_id)
                and volume > float(self.config.volume_check_short)
                and fsignal_fall
                and bear_price
                and macd_cross
            )

        self._prev_fsignal = fsignal
        self._prev_long_stop = long_stop
        self._prev_short_stop = short_stop
        self._prev_close_for_dir = close
        if not trade:
            return None
        return long_entry, short_entry

    def _any_open_tol_cross(
        self,
        closes: deque[float],
        opens: deque[float],
        tols: deque[float],
        *,
        up: bool,
    ) -> bool:
        if len(closes) < 2:
            return False
        c_vals = list(closes)
        o_vals = list(opens)
        t_vals = list(tols)
        lookback = min(len(c_vals) - 1, int(self.config.price_cross_lookback))
        for offset in range(lookback + 1):
            idx = -1 - offset
            prev_idx = idx - 1
            if abs(prev_idx) > len(c_vals):
                break
            threshold = o_vals[idx] + t_vals[idx] if up else o_vals[idx] - t_vals[idx]
            prev_threshold = o_vals[prev_idx] + t_vals[prev_idx] if up else o_vals[prev_idx] - t_vals[prev_idx]
            if up:
                if crossed_over(c_vals[prev_idx], prev_threshold, c_vals[idx], threshold):
                    return True
            elif crossed_under(c_vals[prev_idx], prev_threshold, c_vals[idx], threshold):
                return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _ensure_stop(self, *, is_long: bool) -> bool:
        """Rebuild a missing initial stop from ``avg_px_open``; False without a record."""
        if self._stop_price is not None:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        if is_long:
            self._stop_price = entry * (1.0 - float(self.config.initial_stop_long_pct))
        else:
            self._stop_price = entry * (1.0 + float(self.config.initial_stop_short_pct))
        return True

    def _open(self, side: OrderSide, close: float) -> None:
        """Submit a sized entry and record its source initial stop only when submitted."""
        if not self._enter(side, close):
            return
        if side == OrderSide.BUY:
            self._stop_price = close * (1.0 - float(self.config.initial_stop_long_pct))
        else:
            self._stop_price = close * (1.0 + float(self.config.initial_stop_short_pct))

    def _reverse(self, side: OrderSide, close: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, close)
        self._stop_price = None
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._open(side, close)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._st_ema.reset()
        self._st_vwap.reset()
        self._atr.reset()
        self._atr_signal.reset()
        self._fast.reset()
        self._med.reset()
        self._slow.reset()
        self._macd_hist.clear()
        self._signal_hist.clear()
        self._fmacd_hist.clear()
        self._fsignal_hist.clear()
        self._smacd_hist.clear()
        self._ssignal_hist.clear()
        self._close_hist.clear()
        self._open_hist.clear()
        self._tol_hist.clear()
        self._dir_hist.clear()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._long_stop = None
        self._short_stop = None
        self._prev_long_stop = None
        self._prev_short_stop = None
        self._dir = 1
        self._prev_fsignal = None
        self._stop_price = None
        self._prev_close_for_dir = None
        self._signal_ema.reset()
        self._fsignal_ema.reset()
        self._ssignal_ema.reset()
        self._exit_pending = False
        self._deferred_entry = None
