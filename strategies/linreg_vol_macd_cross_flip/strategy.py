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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "linreg-vol-macd-cross-flip"


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._values: list[float] = []
        self._weight_sum = period * (period + 1) / 2

    def update(self, price: float) -> None:
        self._values.append(price)
        if len(self._values) > self.period:
            self._values.pop(0)
        if len(self._values) == self.period:
            self.value = sum(
                weight * item for weight, item in enumerate(self._values, start=1)
            ) / self._weight_sum

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._values.clear()


def _linreg_predict(prices: deque[float], volumes: deque[float], current_vol: float) -> float | None:
    n = len(prices)
    if n == 0:
        return None
    xs = list(volumes)
    ys = list(prices)
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    denom = sum((x - xbar) ** 2 for x in xs)
    if denom == 0.0:
        return ys[-1]
    b = sum((xs[i] - xbar) * (ys[i] - ybar) for i in range(n)) / denom
    a = ybar - b * xbar
    return a + b * current_vol


def _rising(values: deque[float], count: int) -> bool:
    if len(values) < count + 1:
        return False
    seq = list(values)[-(count + 1):]
    return all(seq[i] < seq[i + 1] for i in range(count))


def _falling(values: deque[float], count: int) -> bool:
    if len(values) < count + 1:
        return False
    seq = list(values)[-(count + 1):]
    return all(seq[i] > seq[i + 1] for i in range(count))


class LinregVolMacdCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reg_length: PositiveInt = 63
    linear_lookback: PositiveInt = 27
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class LinregVolMacdCrossFlip(Strategy):
    """Volume-linear-regression predicted price WMA cross with MACD filter.

    FMZ index 4130 (多空线性交叉策略Long-Short-Linear-Regression-Crossover-Strategy.md).
    Linreg of close on volume; long when predicted crosses above WMA(predicted) with MACD
    line above signal and rising MACD; short when MACD falling below signal with falling
    lows. Source ``period: 3h`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``; lengths
    rescaled 21→63 and 9→27.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and defers the new side until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a signal bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: LinregVolMacdCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        reg_len = int(config.reg_length)
        self._prices: deque[float] = deque(maxlen=reg_len)
        self._volumes: deque[float] = deque(maxlen=reg_len)
        self._predicted_wma = _WeightedMovingAverage(int(config.linear_lookback))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._predicted_hist: deque[float] = deque(maxlen=4)
        self._macd_hist: deque[float] = deque(maxlen=4)
        self._low_hist: deque[float] = deque(maxlen=4)
        self._prev_predicted: float | None = None
        self._prev_wma: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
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
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._open(OrderSide.BUY, close, in_position=is_short)
        elif short_sig and not is_short:
            self._open(OrderSide.SELL, close, in_position=is_long)

    def _open(self, side: OrderSide, close: float, *, in_position: bool) -> None:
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        low = bar.low.as_double()
        self._prices.append(close)
        self._volumes.append(volume)
        predicted = _linreg_predict(self._prices, self._volumes, volume)
        if predicted is None:
            return None
        self._predicted_wma.update(predicted)
        if not self._predicted_wma.initialized:
            return None
        wma = float(self._predicted_wma.value)
        self._macd_fast.update_raw(predicted)
        self._macd_slow.update_raw(predicted)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        self._predicted_hist.append(predicted)
        self._macd_hist.append(macd_line)
        self._low_hist.append(low)
        prev_pred = self._prev_predicted
        prev_wma = self._prev_wma
        long_sig = False
        short_sig = False
        if prev_pred is not None and prev_wma is not None:
            cross_up = prev_pred <= prev_wma and predicted > wma
            macdlong = cross_up and signal_line < macd_line
            macdrise = _rising(self._macd_hist, 2)
            long_sig = macdlong and macdrise
            macdfall = _falling(self._macd_hist, 1)
            macdsell = macd_line < signal_line
            short_sig = macdfall and macdsell and _falling(self._low_hist, 2)
        self._prev_predicted = predicted
        self._prev_wma = wma
        if not trade:
            return None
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prices.clear()
        self._volumes.clear()
        self._predicted_wma.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._predicted_hist.clear()
        self._macd_hist.clear()
        self._low_hist.clear()
        self._prev_predicted = None
        self._prev_wma = None
        self._exit_pending = False
        self._deferred_entry = None
