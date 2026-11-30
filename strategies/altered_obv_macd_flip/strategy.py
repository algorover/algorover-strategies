from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def rising(values: tuple[float, ...], length: int) -> bool:
    if len(values) < length + 1:
        return False
    return all(values[i] > values[i + 1] for i in range(length))


def falling(values: tuple[float, ...], length: int) -> bool:
    if len(values) < length + 1:
        return False
    return all(values[i] < values[i + 1] for i in range(length))


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def signal_line(self) -> float:
        return self.signal.value

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if self.fast.initialized and self.slow.initialized:
            self.line = float(self.fast.value) - float(self.slow.value)
            self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class AlteredObvMacdFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 60


class AlteredObvMacdFlip(Strategy):
    """Altered OBV MACD crossover with price MACD short filter.

    FMZ index 3437 (Altered-OBV-and-MACD-Quantitative-Trading-Strategy.md).
    Long when altered-OBV MACD crosses above signal with 2-bar MACD rise; short
    when MACD falling, below signal, price MACD bearish, and 2-bar low fall.
    SMA trend filters in Pine are display-only (not in entry booleans). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine sizing.

    Changelog 2026-08-14: initial port; unused SMA gate omitted per executable Pine.
    """

    def __init__(self, config: AlteredObvMacdFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._obv_alt = 0.0
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._fast = ExponentialMovingAverage(int(config.fast_length))
        self._slow = ExponentialMovingAverage(int(config.slow_length))
        self._signal = ExponentialMovingAverage(int(config.signal_length))
        self._price_macd = _Macd(
            int(config.fast_length),
            int(config.slow_length),
            int(config.signal_length),
        )
        self._macd_hist: deque[float] = deque(maxlen=3)
        self._low_hist: deque[float] = deque(maxlen=3)
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._prev_price_macd = 0.0
        self._prev_price_signal = 0.0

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        if self._prev_close is not None:
            if close < self._prev_close and open_px < close:
                chng = 1.0
            elif close > self._prev_close:
                chng = 1.0
            else:
                chng = -1.0
            self._obv_alt += (1.0 if chng > 0 else -1.0) * volume

        self._fast.update_raw(self._obv_alt)
        self._slow.update_raw(self._obv_alt)
        self._price_macd.update_raw(close)

        ready = (
            self._fast.initialized
            and self._slow.initialized
            and self._signal.initialized
            and self._price_macd.initialized
        )
        if not ready:
            self._prev_close = close
            self._prev_open = open_px
            return

        macd = self._fast.value - self._slow.value
        self._signal.update_raw(macd)
        if not self._signal.initialized:
            self._prev_close = close
            self._prev_open = open_px
            return

        sig = self._signal.value
        self._macd_hist.appendleft(macd)
        self._low_hist.appendleft(low)

        long_sig = False
        short_sig = False
        if len(self._macd_hist) >= 3 and len(self._low_hist) >= 3:
            macd_vals = tuple(self._macd_hist)
            low_vals = tuple(self._low_hist)
            long_sig = crossed_over(self._prev_macd, self._prev_signal, macd, sig) and rising(
                macd_vals,
                2,
            )
            short_sig = (
                falling(macd_vals, 1)
                and macd < sig
                and self._price_macd.line < self._price_macd.signal_line
                and falling(low_vals, 2)
            )

        if trade and not self._has_pending():
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            if long_sig:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if not is_long:
                    self._enter(OrderSide.BUY, close)
            elif short_sig:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if not is_short:
                    self._enter(OrderSide.SELL, close)

        self._prev_macd = macd
        self._prev_signal = sig
        self._prev_price_macd = self._price_macd.line
        self._prev_price_signal = self._price_macd.signal_line
        self._prev_close = close
        self._prev_open = open_px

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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="altered_obv_macd_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="altered_obv_macd_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._obv_alt = 0.0
        self._prev_close = None
        self._prev_open = None
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self._price_macd.reset()
        self._macd_hist.clear()
        self._low_hist.clear()
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._prev_price_macd = 0.0
        self._prev_price_signal = 0.0
