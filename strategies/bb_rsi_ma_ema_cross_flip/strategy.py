from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbRsiMaEmaCrossFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 5
    bb_mult: PositiveFloat = 1.5
    rsi_period: PositiveInt = 7
    rsi_cross_slow: PositiveInt = 25
    rsi_cross_fast: PositiveInt = 75
    sma_fast: PositiveInt = 5
    sma_slow: PositiveInt = 10
    ema_fast: PositiveInt = 20
    ema_slow: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbRsiMaEmaCrossFlip(Strategy):
    """BB/RSI/MA/EMA multi-cross long-short flip with open-based band exits.

    FMZ index 3299 (Trend-Tracking-Strategy-Based-on-Multi-indicator.md). Executable
    Pine long ``idunno``: price below SMA5/10 and EMA20/30, ``crossunder(close,lower)``,
    ``crossunder(rsi(7), rsi(25))``, ``crossunder(close,basis)``. Short ``idunno2`` mirror
    with ``crossover`` legs. Close long on ``crossover(open, upper)``; close short on
    ``crossunder(open, lower)``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Pine uses RSI threshold inputs as RSI lengths for cross series — ported literally.
    """

    def __init__(self, config: BbRsiMaEmaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._bb_closes: deque[float] = deque(maxlen=bb_len)
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._rsi_slow = RelativeStrengthIndex(int(config.rsi_cross_slow), ma_type=MovingAverageType.WILDER)
        self._rsi_fast = RelativeStrengthIndex(int(config.rsi_cross_fast), ma_type=MovingAverageType.WILDER)
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow))
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._prev_rsi: float | None = None
        self._prev_rsi_slow: float | None = None
        self._prev_rsi_fast: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_basis: float | None = None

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
        if self._real_loss_exit(bar.close.as_double()):
            return
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        long_entry, short_entry, long_exit, short_exit = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if is_short and short_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if long_entry:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif short_entry:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        prev_close = self._prev_close
        prev_open = self._prev_open
        prev_rsi = self._prev_rsi
        prev_rsi_slow = self._prev_rsi_slow
        prev_rsi_fast = self._prev_rsi_fast
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        prev_basis = self._prev_basis

        self._bb_closes.append(close)
        self._rsi.handle_bar(bar)
        self._rsi_slow.handle_bar(bar)
        self._rsi_fast.handle_bar(bar)
        self._sma_fast.handle_bar(bar)
        self._sma_slow.handle_bar(bar)
        self._ema_fast.handle_bar(bar)
        self._ema_slow.handle_bar(bar)

        bb_len = int(self.config.bb_length)
        if (
            len(self._bb_closes) < bb_len
            or not self._rsi.initialized
            or not self._rsi_slow.initialized
            or not self._rsi_fast.initialized
            or not self._sma_fast.initialized
            or not self._sma_slow.initialized
            or not self._ema_fast.initialized
            or not self._ema_slow.initialized
        ):
            self._store_prev(close, open_, prev_upper, prev_lower, prev_basis)
            return None

        basis = sum(self._bb_closes) / bb_len
        dev = float(self.config.bb_mult) * pstdev(self._bb_closes)
        upper = basis + dev
        lower = basis - dev
        rsi = float(self._rsi.value)
        rsi_slow = float(self._rsi_slow.value)
        rsi_fast = float(self._rsi_fast.value)
        sma5 = float(self._sma_fast.value)
        sma10 = float(self._sma_slow.value)
        ema20 = float(self._ema_fast.value)
        ema30 = float(self._ema_slow.value)

        long_entry = short_entry = long_exit = short_exit = False
        if trade and prev_close is not None and prev_rsi is not None and prev_rsi_slow is not None:
            if prev_upper is not None and prev_lower is not None and prev_basis is not None:
                long_entry = (
                    close < sma5
                    and close < sma10
                    and close < ema20
                    and close < ema30
                    and crossed_under(prev_close, prev_lower, close, lower)
                    and crossed_under(prev_rsi, prev_rsi_slow, rsi, rsi_slow)
                    and crossed_under(prev_close, prev_basis, close, basis)
                )
                short_entry = (
                    close > sma5
                    and close > sma10
                    and close > ema20
                    and close > ema30
                    and crossed_over(prev_close, prev_upper, close, upper)
                    and prev_rsi_fast is not None
                    and crossed_over(prev_rsi, prev_rsi_fast, rsi, rsi_fast)
                    and crossed_over(prev_close, prev_basis, close, basis)
                )
            if prev_open is not None and prev_upper is not None and prev_lower is not None:
                long_exit = crossed_over(prev_open, prev_upper, open_, upper)
                short_exit = crossed_under(prev_open, prev_lower, open_, lower)

        self._store_prev(close, open_, upper, lower, basis, rsi, rsi_slow, rsi_fast)
        if not trade:
            return None
        return long_entry, short_entry, long_exit, short_exit

    def _store_prev(
        self,
        close: float,
        open_: float,
        upper: float | None,
        lower: float | None,
        basis: float | None,
        rsi: float | None = None,
        rsi_slow: float | None = None,
        rsi_fast: float | None = None,
    ) -> None:
        self._prev_close = close
        self._prev_open = open_
        if upper is not None:
            self._prev_upper = upper
        if lower is not None:
            self._prev_lower = lower
        if basis is not None:
            self._prev_basis = basis
        if rsi is not None:
            self._prev_rsi = rsi
        if rsi_slow is not None:
            self._prev_rsi_slow = rsi_slow
        if rsi_fast is not None:
            self._prev_rsi_fast = rsi_fast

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

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-ma-ema-cross-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-ma-ema-cross-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _real_loss_exit(self, close: float) -> bool:
        """Flatten after an adverse completed-bar move from the actual fill average."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        if self.portfolio.is_net_long(self.config.instrument_id) and close <= average * (
            1.0 - float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self.portfolio.is_net_short(self.config.instrument_id) and close >= average * (
            1.0 + float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bb_closes.clear()
        self._rsi.reset()
        self._rsi_slow.reset()
        self._rsi_fast.reset()
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._prev_close = None
        self._prev_open = None
        self._prev_rsi = None
        self._prev_rsi_slow = None
        self._prev_rsi_fast = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_basis = None
