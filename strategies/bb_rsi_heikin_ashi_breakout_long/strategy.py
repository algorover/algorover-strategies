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


class BbRsiHeikinAshiBreakoutLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_momentum_floor: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90


class BbRsiHeikinAshiBreakoutLong(Strategy):
    """Bollinger breakout long with Heikin-Ashi color and RSI filters.

    FMZ index 3926 (Multi-Indicator-Momentum-Breakout-with-Smoothed-Candlestick-Trading-Strategy.md).
    Enter long when Heikin-Ashi close exceeds open, close breaks above the upper
    Bollinger band, and RSI is above 50. Exit when Heikin-Ashi turns red or RSI
    reaches 70. Source ``period: 6h`` → ``6-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbRsiHeikinAshiBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._ha_open: float | None = None
        self._ha_close: float | None = None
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
        long_entry, long_exit = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        close = bar.close.as_double()
        low = bar.low.as_double()

        if is_long and self._entry_price > 0.0:
            stop = self._entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if low <= stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
                is_long = False

        if long_exit and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_long = False

        if long_entry and not is_long:
            if self._enter(close):
                self._entry_price = close

    def _bb_upper(self) -> float | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        return basis + float(self.config.bb_multiplier) * deviation

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update(close)

        ha_close = (open_ + high + low + close) / 4.0
        if self._ha_open is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._ha_open + self._ha_close) / 2.0  # type: ignore[operator]
        self._ha_open = ha_open
        self._ha_close = ha_close

        if not self._rsi.initialized:
            return None
        upper = self._bb_upper()
        if upper is None:
            return None

        heikin_green = ha_close > ha_open
        heikin_red = ha_close < ha_open
        long_entry = heikin_green and close > upper and self._rsi.value > float(self.config.rsi_momentum_floor)
        long_exit = heikin_red or self._rsi.value >= float(self.config.rsi_overbought)
        if not trade:
            return long_entry, long_exit
        return long_entry, long_exit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
                strategy_slug="bb-rsi-heikin-ashi-breakout-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-heikin-ashi-breakout-long",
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
        self._ha_open = self._ha_close = None
        self._entry_price = 0.0
