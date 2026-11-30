from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbAtrTrailCrossFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_stddev: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30


class BbAtrTrailCrossFlip(Strategy):
    """Bollinger cross entries with ratcheting ATR trailing stop exits.

    FMZ index 5233 (Adaptive-Bollinger-Bands-ATR-Trailing-Stop-Trading-Strategy.md).
    Long on ``crossover(close, lower_band)``; short on ``crossunder(close, upper_band)``.
    While open, ``long_stop = max(close - atr*m, long_stop[1])`` (short symmetric min).
    Exit long on ``crossunder(close, long_stop)``; exit short on ``crossover(close, short_stop)``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbAtrTrailCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._prev_long_stop: float | None = None
        self._prev_short_stop: float | None = None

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
        long_entry, short_entry, exit_long, exit_short = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._long_stop = None
            is_long = False
        if is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._short_stop = None
            is_short = False

        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._short_stop = None
            self._enter(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._long_stop = None
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_stddev) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_close = self._prev_close
        prior_lower = self._prev_lower
        prior_upper = self._prev_upper
        self._closes.append(close)
        self._atr.update(high, low, close)
        bands = self._bands()
        if bands is None or not self._atr.initialized:
            self._prev_close = close
            if bands is not None:
                _, upper, lower = bands
                self._prev_upper = upper
                self._prev_lower = lower
            return None
        _, upper, lower = bands
        atr = float(self._atr.value) * float(self.config.atr_multiplier)

        if trade:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            if is_long:
                candidate = close - atr
                self._long_stop = max(candidate, self._long_stop if self._long_stop is not None else candidate)
            else:
                self._long_stop = None
            if is_short:
                candidate = close + atr
                self._short_stop = min(candidate, self._short_stop if self._short_stop is not None else candidate)
            else:
                self._short_stop = None
        else:
            is_long = is_short = False

        long_entry = short_entry = False
        if prior_close is not None and prior_lower is not None and prior_upper is not None:
            long_entry = _crossed_over(prior_close, prior_lower, close, lower)
            short_entry = _crossed_under(prior_close, prior_upper, close, upper)

        exit_long = exit_short = False
        if trade:
            if (
                is_long
                and self._prev_long_stop is not None
                and self._long_stop is not None
            ):
                exit_long = _crossed_under(prior_close or close, self._prev_long_stop, close, self._long_stop)
            if (
                is_short
                and self._prev_short_stop is not None
                and self._short_stop is not None
            ):
                exit_short = _crossed_over(prior_close or close, self._prev_short_stop, close, self._short_stop)

        self._prev_long_stop = self._long_stop
        self._prev_short_stop = self._short_stop
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return None
        return long_entry, short_entry, exit_long, exit_short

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
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-atr-trail-cross-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-atr-trail-cross-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._long_stop = None
        self._short_stop = None
        self._prev_long_stop = None
        self._prev_short_stop = None
