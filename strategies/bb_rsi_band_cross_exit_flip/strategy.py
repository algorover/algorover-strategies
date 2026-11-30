from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class BbRsiBandCrossExitFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    stop_loss_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 90


class BbRsiBandCrossExitFlip(Strategy):
    """Bollinger cross entries with RSI filter and opposite-band cross exits.

    FMZ index 4916 (Rose-Cross-Star-Dual-Indicator-Volatility-Strategy.md).
    Pine: long on ``crossover(close, lower)`` with RSI below 30; short on
    ``crossunder(close, upper)`` with RSI above 70. Close long on upper-band
    crossunder; close short on lower-band crossover. Distinct from flip-only
    ``bb_rsi_cross_flip`` (3725) which has no band-cross closes. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbRsiBandCrossExitFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0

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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, long_exit, short_exit = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and self._entry_price > 0.0 and close <= self._entry_price * (1.0 - float(self.config.stop_loss_pct)):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_long = False
        elif is_short and self._entry_price > 0.0 and close >= self._entry_price * (1.0 + float(self.config.stop_loss_pct)):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_short = False
        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._enter(OrderSide.BUY, close):
                self._entry_price = close
        elif short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._enter(OrderSide.SELL, close):
                self._entry_price = close
        if long_exit and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
        if short_exit and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        self._closes.append(close)
        self._rsi.update(close)
        bands = self._bands()
        if bands is None or not self._rsi.initialized:
            if bands is not None:
                _, upper, lower = bands
                self._prev_upper = upper
                self._prev_lower = lower
            self._prev_close = close
            return None
        _, upper, lower = bands
        rsi = float(self._rsi.value)
        long_entry = short_entry = long_exit = short_exit = False
        if trade and prev_close is not None and prev_lower is not None and prev_upper is not None:
            long_entry = (
                crossed_over(prev_close, prev_lower, close, lower)
                and rsi < float(self.config.rsi_oversold)
            )
            short_entry = (
                crossed_under(prev_close, prev_upper, close, upper)
                and rsi > float(self.config.rsi_overbought)
            )
            long_exit = crossed_under(prev_close, prev_upper, close, upper)
            short_exit = crossed_over(prev_close, prev_lower, close, lower)
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return None
        return long_entry, short_entry, long_exit, short_exit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            return True
        return False

    def _qty(self, price: float):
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
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-band-cross-exit-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-band-cross-exit-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._entry_price = 0.0
