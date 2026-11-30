from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class CctbboReversalTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    bar_type: BarType
    stddev_length: PositiveInt = 20
    ema_length: PositiveInt = 2
    margin: float = 0.0
    use_high_source: bool = True
    trail_offset_pct: PositiveFloat = 0.013
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class CctbboReversalTrailFlip(Strategy):
    """CCT Bollinger Band Oscillator crossover flip with percent trailing stop.

    FMZ index 3480 (CCTBBO-Reversal-Tracking-Strategy.md). Pine pulls daily high
    via ``request.security(..., "1440", ...)`` → ``1-DAY-LAST-EXTERNAL``. Long on
    ``crossover(cctbbo, ema)`` with spread > margin; short on crossunder with spread
    < -margin. Trailing offset 0.013 (1.3% of price). ``notional_fraction`` replaces
    100% equity sizing.
    """

    def __init__(self, config: CctbboReversalTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_cct = _PineEma(int(config.ema_length))
        self._src_hist: deque[float] = deque(maxlen=int(config.stddev_length))
        self._prev_cct: float | None = None
        self._prev_ema: float | None = None
        self._peak_price = 0.0
        self._trough_price = 0.0
        self._trail_stop_price = 0.0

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
        if state is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        offset = float(self.config.trail_offset_pct)
        if is_long:
            self._peak_price = max(self._peak_price, high)
            self._trail_stop_price = self._peak_price * (1.0 - offset)
            if low <= self._trail_stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trail()
                is_long = False
        elif is_short:
            self._trough_price = min(self._trough_price, low) if self._trough_price > 0.0 else low
            self._trail_stop_price = self._trough_price * (1.0 + offset)
            if high >= self._trail_stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trail()
                is_short = False
        if self._has_pending():
            return
        if state["long_signal"]:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
                self._peak_price = high
                self._trail_stop_price = self._peak_price * (1.0 - offset)
        elif state["short_signal"]:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
                self._trough_price = low
                self._trail_stop_price = self._trough_price * (1.0 + offset)

    def _cctbbo(self, src: float) -> float | None:
        self._src_hist.append(src)
        length = int(self.config.stddev_length)
        if len(self._src_hist) < length:
            return None
        window = list(self._src_hist)
        sma = sum(window) / length
        variance = sum((x - sma) ** 2 for x in window) / length
        stdev = sqrt(variance)
        if stdev == 0.0:
            return 50.0
        return 100.0 * (src + 2.0 * stdev - sma) / (4.0 * stdev)

    def _advance(self, bar: Bar, *, trade: bool):
        src = bar.high.as_double() if self.config.use_high_source else bar.close.as_double()
        cct = self._cctbbo(src)
        if cct is None:
            return None
        ema_val = self._ema_cct.update(cct)
        prev_cct = self._prev_cct
        prev_ema = self._prev_ema
        long_signal = short_signal = False
        if prev_cct is not None and prev_ema is not None:
            spread = cct - ema_val
            long_signal = (
                _crossed_over(prev_cct, prev_ema, cct, ema_val)
                and spread > float(self.config.margin)
            )
            short_signal = (
                _crossed_under(prev_cct, prev_ema, cct, ema_val)
                and spread < -float(self.config.margin)
            )
        self._prev_cct = cct
        self._prev_ema = ema_val
        if not trade:
            return None
        return {"long_signal": long_signal, "short_signal": short_signal}

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _reset_trail(self) -> None:
        self._peak_price = 0.0
        self._trough_price = 0.0
        self._trail_stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="cctbbo-reversal-trail-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cctbbo-reversal-trail-flip", instrument_id=str(self.config.instrument_id),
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
        self._ema_cct.reset()
        self._src_hist.clear()
        self._prev_cct = None
        self._prev_ema = None
        self._reset_trail()
