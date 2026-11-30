from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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


STRATEGY_SLUG = "hull-channel-linreg-swing"


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


def _linreg(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    n = len(window)
    x_mean = (n - 1) / 2.0
    y_mean = sum(window) / n
    num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window))
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0.0:
        return y_mean
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1)


class HullChannelLinregSwingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 377
    ema_signal_length: PositiveInt = 89
    channel_length: PositiveInt = 34
    linreg_length: PositiveInt = 89
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class HullChannelLinregSwing(Strategy):
    """Hull swing bias with PAC channel, EMA signal, and linear regression entries.

    FMZ index 3703 (基于频道和线性回归的Hull-MA摆荡策略Hull-MA-Channel-and-Linear-Regression-Swing-Trading-Strategy.md).
    Long when hull up and price crosses above channel high with linreg below high; short mirror.
    Exits on widened channel distance versus fast linreg. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending. A net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HullChannelLinregSwingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hull = int(config.hull_period)
        self._hull_half = max(1, round(hull / 2))
        self._hull_sqrt = max(1, round(math.sqrt(hull)))
        hist = hull * 3 + int(config.linreg_length) + 20
        self._closes: deque[float] = deque(maxlen=hist)
        self._lagged_closes: deque[float] = deque(maxlen=hist)
        self._diff_hist: deque[float] = deque(maxlen=hist)
        self._lag_diff_hist: deque[float] = deque(maxlen=hist)
        self._signal_ema = ExponentialMovingAverage(int(config.ema_signal_length))
        self._pac_close = ExponentialMovingAverage(int(config.channel_length))
        self._pac_low = ExponentialMovingAverage(int(config.channel_length))
        self._pac_high = ExponentialMovingAverage(int(config.channel_length))
        self._linreg_closes: deque[float] = deque(maxlen=int(config.linreg_length) + 5)
        self._linreg_fast_closes: deque[float] = deque(maxlen=int(config.channel_length) + 5)
        self._prev_close: float | None = None
        self._prev_pac_low: float | None = None
        self._prev_pac_high: float | None = None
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
        prev_close = self._prev_close
        prev_pac_low = self._prev_pac_low
        prev_pac_high = self._prev_pac_high
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None or prev_close is None or prev_pac_low is None or prev_pac_high is None:
            return

        close = bar.close.as_double()
        (
            n1,
            long_bias,
            signal_ma,
            pac_l,
            pac_h,
            linereg,
            lineregf,
        ) = state
        channel_width = pac_h - pac_l

        close_long = (
            channel_width > 0.0
            and lineregf - pac_h > channel_width * 2.0
            and close < lineregf
            and linereg > signal_ma
        )
        close_short = (
            channel_width > 0.0
            and pac_l - lineregf > channel_width * 2.0
            and close > lineregf
            and linereg < signal_ma
        )

        if is_long and close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif is_short and close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        if not long_bias:
            short_entry = (
                close < signal_ma
                and prev_close > prev_pac_low
                and linereg > pac_l
                and close < n1
                and pac_l < n1
            )
            if short_entry and not is_short:
                self._open_or_defer(OrderSide.SELL, close)
        else:
            long_entry = (
                close > signal_ma
                and prev_close < prev_pac_high
                and linereg < pac_h
                and close > n1
                and pac_h > n1
            )
            if long_entry and not is_long:
                self._open_or_defer(OrderSide.BUY, close)

    def _open_or_defer(self, side: OrderSide, price: float) -> None:
        if not self._is_flat():
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        lagged = self._prev_close
        self._closes.append(close)
        if lagged is not None:
            self._lagged_closes.append(lagged)

        n2ma = _wma(self._closes, self._hull_half)
        nma = _wma(self._closes, int(self.config.hull_period))
        n2ma1 = _wma(self._lagged_closes, self._hull_half) if lagged is not None else None
        nma1 = _wma(self._lagged_closes, int(self.config.hull_period)) if lagged is not None else None

        n1 = None
        n2 = None
        if n2ma is not None and nma is not None:
            self._diff_hist.append(2.0 * n2ma - nma)
            n1 = _wma(self._diff_hist, self._hull_sqrt)
        if n2ma1 is not None and nma1 is not None:
            self._lag_diff_hist.append(2.0 * n2ma1 - nma1)
            n2 = _wma(self._lag_diff_hist, self._hull_sqrt)

        self._signal_ema.update_raw(close)
        self._pac_close.update_raw(close)
        self._pac_low.update_raw(low)
        self._pac_high.update_raw(high)
        self._linreg_closes.append(close)
        self._linreg_fast_closes.append(close)

        if (
            n1 is None
            or n2 is None
            or not self._signal_ema.initialized
            or not self._pac_low.initialized
            or not self._pac_high.initialized
        ):
            if trade:
                self._prev_close = close
                self._prev_pac_low = float(self._pac_low.value) if self._pac_low.initialized else None
                self._prev_pac_high = float(self._pac_high.value) if self._pac_high.initialized else None
            return None

        linereg = _linreg(self._linreg_closes, int(self.config.linreg_length))
        lineregf = _linreg(self._linreg_fast_closes, int(self.config.channel_length))
        if linereg is None or lineregf is None:
            if trade:
                self._prev_close = close
                self._prev_pac_low = float(self._pac_low.value)
                self._prev_pac_high = float(self._pac_high.value)
            return None

        signal_ma = float(self._signal_ema.value)
        pac_l = float(self._pac_low.value)
        pac_h = float(self._pac_high.value)
        long_bias = n1 > n2

        if trade:
            self._prev_close = close
            self._prev_pac_low = pac_l
            self._prev_pac_high = pac_h

        return n1, long_bias, signal_ma, pac_l, pac_h, linereg, lineregf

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
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._lagged_closes.clear()
        self._diff_hist.clear()
        self._lag_diff_hist.clear()
        self._signal_ema.reset()
        self._pac_close.reset()
        self._pac_low.reset()
        self._pac_high.reset()
        self._linreg_closes.clear()
        self._linreg_fast_closes.clear()
        self._prev_close = None
        self._prev_pac_low = None
        self._prev_pac_high = None
