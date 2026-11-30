from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "multi-ma-high-low-channel-bracket-flip"


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


def _alma(values: deque[float], *, length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    m = offset * (length - 1)
    s = length / sigma
    norm = 0.0
    total = 0.0
    for i in range(length):
        weight = math.exp(-((i - m) ** 2) / (2.0 * s * s))
        norm += weight
        total += window[length - 1 - i] * weight
    if norm <= 0.0:
        return None
    return total / norm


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


def _rma(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    return (prev * (length - 1) + value) / length


def _vwma(values: deque[float], volumes: deque[float], period: int) -> float | None:
    if len(values) < period or len(volumes) < period:
        return None
    v = list(values)[-period:]
    vol = list(volumes)[-period:]
    denom = sum(vol)
    if denom <= 0.0:
        return sum(v) / len(v)
    return sum(x * w for x, w in zip(v, vol)) / denom


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class MultiMaHighLowChannelBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 12
    take_profit_long_pct: PositiveFloat = 0.06
    stop_loss_long_pct: PositiveFloat = 0.05
    take_profit_short_pct: PositiveFloat = 0.045
    stop_loss_short_pct: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiMaHighLowChannelBracketFlip(Strategy):
    """Seven-MA high/low channel breakout with percent brackets and channel exits.

    FMZ index 3802 (Multi-Period-Moving-Average-Channel-Trend-Following-Strategy.md).
    ``avg_high`` / ``avg_low`` average SMA, EMA, WMA, ALMA, RMA, linreg and VWMA on high/low.
    Long when ``close > avg_high``, short when ``close < avg_low``; percent TP/SL brackets plus
    ``crossunder(low, avg_low)`` / ``crossover(high, avg_high)`` closes. Chart TF: source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Date window inputs ignored (full backtest window).
    Review 2026-08-17: refresh percent brackets from current close each bar while in position.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal (also after a channel exit)
    closes reduce-only first and opens only in ``on_position_closed`` once flat with
    nothing pending. The source percent brackets are re-anchored to each close, so
    ``stop_loss_pct`` adds a loss exit from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Bracket and
    stop hits latch reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: MultiMaHighLowChannelBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.ma_length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self._sma_high = SimpleMovingAverage(length)
        self._sma_low = SimpleMovingAverage(length)
        self._ema_high = ExponentialMovingAverage(length)
        self._ema_low = ExponentialMovingAverage(length)
        self._rma_high: float | None = None
        self._rma_low: float | None = None
        self._avg_high = 0.0
        self._avg_low = 0.0
        self._prev_low = 0.0
        self._prev_avg_low = 0.0
        self._prev_high = 0.0
        self._prev_avg_high = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and (
            self._risk_exit_hit(high, low, is_long=is_long)
            or self._bracket_hit(high=high, low=low, is_long=is_long)
        )
        long_sig, short_sig, channel_exit_long, channel_exit_short = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            self._clear_brackets()
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
        elif (is_long and channel_exit_long) or (is_short and channel_exit_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            return
        if is_long:
            self._arm_brackets(OrderSide.BUY, close)
        elif is_short:
            self._arm_brackets(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_ma_bundle(
        self,
        *,
        high: float,
        low: float,
        volume: float,
    ) -> tuple[float | None, float | None]:
        length = int(self.config.ma_length)
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._sma_high.update_raw(high)
        self._sma_low.update_raw(low)
        self._ema_high.update_raw(high)
        self._ema_low.update_raw(low)
        self._rma_high = _rma(self._rma_high, high, length)
        self._rma_low = _rma(self._rma_low, low, length)
        if not self._sma_high.initialized:
            return None, None

        wma_h = _wma(self._highs, length)
        wma_l = _wma(self._lows, length)
        alma_h = _alma(self._highs, length=length, offset=0.85, sigma=6.0)
        alma_l = _alma(self._lows, length=length, offset=0.85, sigma=6.0)
        lsma_h = _linreg(self._highs, length)
        lsma_l = _linreg(self._lows, length)
        vwma_h = _vwma(self._highs, self._volumes, length)
        vwma_l = _vwma(self._lows, self._volumes, length)
        if None in (wma_h, wma_l, alma_h, alma_l, lsma_h, lsma_l, vwma_h, vwma_l):
            return None, None

        avg_high = (
            float(self._sma_high.value)
            + float(self._ema_high.value)
            + wma_h
            + alma_h
            + self._rma_high
            + lsma_h
            + vwma_h
        ) / 7.0
        avg_low = (
            float(self._sma_low.value)
            + float(self._ema_low.value)
            + wma_l
            + alma_l
            + self._rma_low
            + lsma_l
            + vwma_l
        ) / 7.0
        return avg_high, avg_low

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        avg_high, avg_low = self._avg_ma_bundle(high=high, low=low, volume=volume)

        long_sig = False
        short_sig = False
        channel_exit_long = False
        channel_exit_short = False
        if trade and avg_high is not None and avg_low is not None:
            long_sig = close > avg_high
            short_sig = close < avg_low
            channel_exit_long = crossed_under(self._prev_low, self._prev_avg_low, low, avg_low)
            channel_exit_short = crossed_over(self._prev_high, self._prev_avg_high, high, avg_high)
            self._avg_high = avg_high
            self._avg_low = avg_low

        if avg_high is not None and avg_low is not None:
            self._prev_low = low
            self._prev_high = high
            self._prev_avg_low = avg_low
            self._prev_avg_high = avg_high
        return long_sig, short_sig, channel_exit_long, channel_exit_short

    def _arm_brackets(self, side: OrderSide, close: float) -> None:
        if side == OrderSide.BUY:
            self._stop_price = close * (1.0 - float(self.config.stop_loss_long_pct))
            self._take_profit_price = close * (1.0 + float(self.config.take_profit_long_pct))
        else:
            self._stop_price = close * (1.0 + float(self.config.stop_loss_short_pct))
            self._take_profit_price = close * (1.0 - float(self.config.take_profit_short_pct))

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._sma_high.reset()
        self._sma_low.reset()
        self._ema_high.reset()
        self._ema_low.reset()
        self._rma_high = None
        self._rma_low = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
