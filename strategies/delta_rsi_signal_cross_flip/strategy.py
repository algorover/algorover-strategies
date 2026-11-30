from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import pow, sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _matrix_get(matrix: list[float], i: int, j: int, nrows: int) -> float:
    return matrix[i + nrows * j]


def _matrix_set(matrix: list[float], value: float, i: int, j: int, nrows: int) -> None:
    matrix[i + nrows * j] = value


def _vnorm(vec: list[float]) -> float:
    return sqrt(sum(x * x for x in vec))


def _qr_diag(a: list[float], nrows: int, ncolumns: int) -> tuple[list[float], list[float]]:
    q = [0.0] * (nrows * ncolumns)
    r = [0.0] * (ncolumns * ncolumns)
    col_a = [0.0] * nrows
    for i in range(nrows):
        col_a[i] = _matrix_get(a, i, 0, nrows)
    norm = _vnorm(col_a)
    _matrix_set(r, norm, 0, 0, ncolumns)
    for i in range(nrows):
        _matrix_set(q, col_a[i] / norm, i, 0, nrows)
    if ncolumns != 1:
        for k in range(1, ncolumns):
            for i in range(nrows):
                col_a[i] = _matrix_get(a, i, k, nrows)
            for j in range(k):
                dot = sum(_matrix_get(q, i, j, nrows) * col_a[i] for i in range(nrows))
                _matrix_set(r, dot, j, k, ncolumns)
                for i in range(nrows):
                    col_a[i] -= dot * _matrix_get(q, i, j, nrows)
            norm = _vnorm(col_a)
            _matrix_set(r, norm, k, k, ncolumns)
            for i in range(nrows):
                _matrix_set(q, col_a[i] / norm, i, k, nrows)
    return q, r


def _transpose(a: list[float], nrows: int, ncolumns: int) -> list[float]:
    out = [0.0] * (nrows * ncolumns)
    for i in range(nrows):
        for j in range(ncolumns):
            _matrix_set(out, _matrix_get(a, i, j, nrows), j, i, ncolumns)
    return out


def _multiply(
    a: list[float],
    b: list[float],
    nrows_a: int,
    ncolumns_a: int,
    ncolumns_b: int,
) -> list[float]:
    nrows_b = ncolumns_a
    out = [0.0] * (nrows_a * ncolumns_b)
    for i in range(nrows_a):
        for j in range(ncolumns_b):
            total = 0.0
            for k in range(ncolumns_a):
                total += _matrix_get(a, i, k, nrows_a) * _matrix_get(b, k, j, nrows_b)
            _matrix_set(out, total, i, j, nrows_a)
    return out


def _pinv(a: list[float], nrows: int, ncolumns: int) -> list[float]:
    q, r = _qr_diag(a, nrows, ncolumns)
    qt = _transpose(q, nrows, ncolumns)
    rinv = [0.0] * (ncolumns * ncolumns)
    _matrix_set(rinv, 1.0 / _matrix_get(r, 0, 0, ncolumns), 0, 0, ncolumns)
    if ncolumns != 1:
        for j in range(1, ncolumns):
            for i in range(j):
                acc = 0.0
                for k in range(i, j):
                    acc += _matrix_get(rinv, i, k, ncolumns) * _matrix_get(r, k, j, ncolumns)
                _matrix_set(rinv, acc, i, j, ncolumns)
            for k in range(j):
                _matrix_set(
                    rinv,
                    -_matrix_get(rinv, k, j, ncolumns) / _matrix_get(r, j, j, ncolumns),
                    k,
                    j,
                    ncolumns,
                )
            _matrix_set(rinv, 1.0 / _matrix_get(r, j, j, ncolumns), j, j, ncolumns)
    return _multiply(rinv, qt, ncolumns, ncolumns, nrows)


def _poly_diff(values: list[float], window: int, degree: int) -> float | None:
    if len(values) < window:
        return None
    j = [0.0] * (window * (degree + 1))
    for i in range(window):
        for d in range(degree + 1):
            _matrix_set(j, pow(float(i), d), i, d, window)
    y_raw = list(values[-window:])
    c = _pinv(j, window, degree + 1)
    coef = _multiply(c, y_raw, degree + 1, window, 1)
    diff = 0.0
    for i in range(1, degree + 1):
        diff += i * _matrix_get(coef, i, 0, degree + 1) * pow(window - 1, i - 1)
    return diff


class DeltaRsiSignalCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    polynomial_order: PositiveInt = 3
    rsi_length: PositiveInt = 21
    frame_length: PositiveInt = 50
    signal_length: PositiveInt = 9
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.62
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 90


class DeltaRsiSignalCrossFlip(Strategy):
    """Delta-RSI signal-line cross long/short flip with optional filters off.

    FMZ index 3308 (Polynomial-Interpolation-Based-RSI-Momentum-Strategy.md).
    Executable Pine defaults: polynomial order 3, RSI 21, frame 50, signal EMA 9,
    signal-line crossing for buy/sell/exit; volume/ATR/RSI filters and SL/TP off.
    Ports Pine QR polynomial differentiator on RSI. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Pine ``endshort`` uses ``drisendlong`` — kept verbatim.
    2026-08-14: fix regression window order (oldest-first, match Pine ``Y_raw``).
    """

    def __init__(self, config: DeltaRsiSignalCrossFlipConfig) -> None:
        super().__init__(config)
        if config.frame_length <= config.polynomial_order:
            raise ValueError("frame_length must exceed polynomial_order")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._signal_ema = ExponentialMovingAverage(int(config.signal_length))
        self._rsi_history: deque[float] = deque(maxlen=int(config.frame_length))
        self._prev_drsi: float | None = None
        self._prev_signal: float | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double())
        if self._holding_limit_reached():
            return
        if signals is None or self._has_pending():
            return

        go_long, go_short, end_long, end_short = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if end_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if end_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if go_long and self.config.allow_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif go_short and self.config.allow_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

    def _advance(self, close: float) -> tuple[bool, bool, bool, bool] | None:
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        self._rsi_history.append(float(self._rsi.value))
        drsi = _poly_diff(
            list(self._rsi_history),
            int(self.config.frame_length),
            int(self.config.polynomial_order),
        )
        if drsi is None:
            return None
        self._signal_ema.update_raw(drsi)
        if not self._signal_ema.initialized:
            return None
        signal = float(self._signal_ema.value)
        prev_drsi = self._prev_drsi
        prev_signal = self._prev_signal
        self._prev_drsi = drsi
        self._prev_signal = signal
        if prev_drsi is None or prev_signal is None:
            return None

        cross_up = prev_drsi <= prev_signal and drsi > signal
        cross_down = prev_drsi >= prev_signal and drsi < signal
        go_long = cross_up
        go_short = cross_down
        end_long = cross_down
        end_short = cross_down
        return go_long, go_short, end_long, end_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
                strategy_slug="delta-rsi-signal-cross-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="delta-rsi-signal-cross-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._rsi.reset()
        self._signal_ema.reset()
        self._rsi_history.clear()
        self._prev_drsi = None
        self._prev_signal = None
