from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DarvasBoxMaBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    box_length: PositiveInt = 5
    ma_period: PositiveInt = 25
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.1
    warmup_days: PositiveInt = 2


class DarvasBoxMaBreakout(Strategy):
    """Trade long breakouts from a sticky Darvas box with an SMA trend filter.

    FMZ strategy 472252 uses hourly bars. A box is captured three bars after a
    new five-bar high when the Pine ``k3 < k2`` condition holds. The captured
    top and bottom remain unchanged until the next qualifying box. A close
    crossing above the top enters long only when above SMA(25), and a close
    crossing below the bottom exits the long position.
    """

    def __init__(self, config: DarvasBoxMaBreakoutConfig) -> None:
        super().__init__(config)
        if int(config.box_length) < 3:
            raise ValueError("box_length must be at least 3")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_period))
        self._highs: deque[float] = deque(maxlen=int(config.box_length))
        self._lows: deque[float] = deque(maxlen=int(config.box_length))
        self._latest_new_high: float | None = None
        self._bars_since_new_high: int | None = None
        self._top_box: float | None = None
        self._bottom_box: float | None = None
        self._previous_close: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy_signal, sell_signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and (sell_signal or self._exit_pending):
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if not is_long:
            self._exit_pending = False
        if buy_signal and not is_long:
            self._enter_long(bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Advance bar state and return ``(buy_signal, sell_signal)``."""
        return self._advance_values(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _advance_values(self, *, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Mirror the Pine rolling windows and sticky ``valuewhen`` boxes."""
        previous_top = self._top_box
        previous_bottom = self._bottom_box

        previous_k1 = max(self._highs) if self._highs else None
        is_new_high = previous_k1 is not None and high > previous_k1
        if is_new_high:
            self._latest_new_high = high
            self._bars_since_new_high = 0
        elif self._bars_since_new_high is not None:
            self._bars_since_new_high += 1

        self._highs.append(high)
        self._lows.append(low)
        box_length = int(self.config.box_length)
        if len(self._highs) >= box_length:
            k2 = max(list(self._highs)[-(box_length - 1) :])
            k3 = max(list(self._highs)[-(box_length - 2) :])
            box1 = k3 < k2
            if (
                self._bars_since_new_high == box_length - 2
                and box1
                and self._latest_new_high is not None
            ):
                self._top_box = self._latest_new_high
                self._bottom_box = min(self._lows)

        self._ma.update_raw(close)
        buy_signal = bool(
            self._ma.initialized
            and self._previous_close is not None
            and previous_top is not None
            and self._top_box is not None
            and self._previous_close <= previous_top
            and close > self._top_box
            and close > float(self._ma.value)
        )
        sell_signal = bool(
            self._previous_close is not None
            and previous_bottom is not None
            and self._bottom_box is not None
            and self._previous_close >= previous_bottom
            and close < self._bottom_box
        )
        self._previous_close = close
        return buy_signal, sell_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
                strategy_slug="darvas-box-ma-breakout", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="darvas-box-ma-breakout", instrument_id=str(self.config.instrument_id),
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
        self._exit_pending = False
        self._ma.reset()
        self._highs.clear()
        self._lows.clear()
        self._latest_new_high = None
        self._bars_since_new_high = None
        self._top_box = None
        self._bottom_box = None
        self._previous_close = None
