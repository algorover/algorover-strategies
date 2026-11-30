from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


def absolute_momentum(closes: list[float], length: int) -> float | None:
    """Return the FMZ absolute CMO value or None when it is not defined."""
    if length < 1:
        raise ValueError("length must be positive")
    if len(closes) < length + 1:
        return None

    window = closes[-(length + 1) :]
    absolute_change_sum = sum(
        abs(window[index] - window[index - 1]) for index in range(1, len(window))
    )
    if absolute_change_sum == 0.0:
        return None
    return abs(100.0 * (window[-1] - window[0]) / absolute_change_sum)


def desired_position(
    indicator_value: float | None,
    previous_position: int,
    top_band: float,
    low_band: float,
    reverse: bool,
) -> int:
    """Return -1, 0, or 1 using the persistent Pine position-state rules."""
    position = previous_position
    if indicator_value is not None:
        if indicator_value > top_band:
            position = -1
        elif indicator_value < low_band:
            position = 1
    return -position if reverse else position


class AbsoluteMomentumIndicatorStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 9
    top_band: float = 70.0
    low_band: float = 20.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 10


class AbsoluteMomentumIndicatorStrategy(Strategy):
    """Trade the persistent position state produced by FMZ absolute CMO.

    FMZ strategy 442108 uses daily close bars. Values above the top band select
    short exposure, values below the low band select long exposure, and values
    between the bands retain the prior state. The source defines no stop-loss or
    take-profit behavior.
    """

    def __init__(self, config: AbsoluteMomentumIndicatorStrategyConfig) -> None:
        super().__init__(config)
        if config.low_band < 0.0:
            raise ValueError("low_band must be non-negative")
        if config.top_band <= config.low_band:
            raise ValueError("top_band must be greater than low_band")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.length) + 1)
        self._position_state = 0
        self._entry_price = 0.0
        self._hold_bars = 0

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

        signal = self._advance(bar)
        if self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return
        if signal == 0:
            return
        if signal == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif signal == -1:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> int:
        self._closes.append(bar.close.as_double())
        value = absolute_momentum(list(self._closes), int(self.config.length))

        # Preserve the unreversed state because Pine applies reversal only to orders.
        raw_position = desired_position(
            value,
            self._position_state,
            float(self.config.top_band),
            float(self.config.low_band),
            False,
        )
        self._position_state = raw_position
        return -raw_position if self.config.reverse else raw_position

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._mark_entry(price)

    def _quantity(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="absolute-momentum-indicator-strategy", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(
            strategy_slug="absolute-momentum-indicator-strategy", instrument_id=str(self.config.instrument_id),
            context={"initial_capital": decision.initial_capital, "leverage": decision.leverage,
                     "order_fraction": decision.order_fraction, "target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._position_state = 0
        self._clear_risk_state()
