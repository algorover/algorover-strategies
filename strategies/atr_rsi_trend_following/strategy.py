from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


Signal = Literal[-1, 0, 1]
SHORT: Signal = -1
FLAT: Signal = 0
LONG: Signal = 1


class SourceAtr:
    """Calculate Pine-style Wilder ATR and retain its simple moving average."""

    def __init__(self, atr_length: int, atr_ma_length: int) -> None:
        if atr_length <= 0 or atr_ma_length <= 0:
            raise ValueError("ATR lengths must be positive")
        self.atr_length = atr_length
        self.atr_ma_length = atr_ma_length
        self.value: float | None = None
        self.average: float | None = None
        self._previous_close: float | None = None
        self._seed: list[float] = []
        self._values: deque[float] = deque(maxlen=atr_ma_length)

    @property
    def initialized(self) -> bool:
        return self.value is not None and self.average is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low if self._previous_close is None else max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.atr_length:
                return
            self.value = sum(self._seed) / self.atr_length
        else:
            self.value = (
                (self.atr_length - 1) * self.value + true_range
            ) / self.atr_length
        self._values.append(self.value)
        if len(self._values) == self.atr_ma_length:
            self.average = sum(self._values) / self.atr_ma_length

    def reset(self) -> None:
        self.value = None
        self.average = None
        self._previous_close = None
        self._seed.clear()
        self._values.clear()


def source_entry_signal(
    *,
    atr_value: float,
    atr_average: float,
    close: float,
    rsi_value: float,
    rsi_entry: int,
    atr_ma_norm_min: float,
    atr_ma_norm_max: float,
) -> Signal:
    """Return the FMZ entry direction after its volatility gates."""
    atr_ma_norm = atr_average / close * 100.0
    if not atr_ma_norm_min <= atr_ma_norm <= atr_ma_norm_max:
        return FLAT
    if atr_value <= atr_average:
        return FLAT
    if rsi_value > 50.0 + rsi_entry:
        return LONG
    if rsi_value < 50.0 - rsi_entry:
        return SHORT
    return FLAT


def source_exit_prices(
    *,
    side: Signal,
    entry_price: float,
    intra_trade_extreme: float,
    trailing_percent: float,
) -> tuple[float, float]:
    """Return source exit prices as ``(stop_price, limit_price)``."""
    if side == LONG:
        return (
            intra_trade_extreme * (1.0 - trailing_percent / 100.0),
            entry_price * 1.03,
        )
    if side == SHORT:
        return (
            intra_trade_extreme * (1.0 + trailing_percent / 100.0),
            entry_price * 0.94,
        )
    raise ValueError("Exit prices require an open position side")


class AtrRsiTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the representable defaults from FMZ 428792."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 26
    atr_ma_length: PositiveInt = 45
    rsi_length: PositiveInt = 15
    rsi_entry: PositiveInt = 10
    atr_ma_norm_min: PositiveFloat = 0.3
    atr_ma_norm_max: PositiveFloat = 0.7
    trailing_percent: PositiveFloat = 1.5
    entry_offset: PositiveFloat = 5.0
    warmup_days: PositiveInt = 4
    trade_start_ns: PositiveInt = 1


class AtrRsiTrendFollowingStrategy(Strategy):
    """Bidirectional hourly ATR-RSI trend strategy with source-style exits."""

    def __init__(self, config: AtrRsiTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(
            config.rsi_length,
            ma_type=MovingAverageType.WILDER,
        )
        self.atr = SourceAtr(config.atr_length, config.atr_ma_length)
        self._intra_trade_high = 0.0
        self._intra_trade_low = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        self.atr.update(high, low, close)

        side = self._position_side()
        if side == FLAT:
            self._intra_trade_high = high
            self._intra_trade_low = low
            if allow_orders:
                self._submit_entry(close)
            return

        if side == LONG:
            self._intra_trade_high = max(self._intra_trade_high, high)
        else:
            self._intra_trade_low = min(self._intra_trade_low, low)
        if allow_orders:
            self._replace_exits(side)

    def _submit_entry(self, close: float) -> None:
        if not self.rsi.initialized or not self.atr.initialized:
            return
        assert self.atr.value is not None
        assert self.atr.average is not None
        signal = source_entry_signal(
            atr_value=self.atr.value,
            atr_average=self.atr.average,
            close=close,
            rsi_value=self.rsi.value * 100.0,
            rsi_entry=self.config.rsi_entry,
            atr_ma_norm_min=float(self.config.atr_ma_norm_min),
            atr_ma_norm_max=float(self.config.atr_ma_norm_max),
        )
        if signal == FLAT:
            return
        self.cancel_all_orders(self.config.instrument_id)
        quantity = self._entry_quantity(close)
        if quantity is None:
            return
        offset = float(self.config.entry_offset)
        raw_price = close + offset if signal == LONG else close - offset
        self._submit_limit(
            OrderSide.BUY if signal == LONG else OrderSide.SELL,
            raw_price,
            quantity,
            reduce_only=False,
        )

    def _entry_quantity(self, price: float) -> float | None:
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
                order_fraction=float(self.config.order_fraction),
                leverage=float(self.config.leverage),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=self.config.max_equivalent_leverage,
                price=price,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr_rsi_trend_following",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        return decision.target_notional / price

    def _replace_exits(self, side: Signal) -> None:
        quantity, entry_price = self._open_position_values()
        if quantity <= 0.0 or entry_price <= 0.0:
            return
        extreme = self._intra_trade_high if side == LONG else self._intra_trade_low
        stop_price, limit_price = source_exit_prices(
            side=side,
            entry_price=entry_price,
            intra_trade_extreme=extreme,
            trailing_percent=float(self.config.trailing_percent),
        )
        exit_side = OrderSide.SELL if side == LONG else OrderSide.BUY
        self.cancel_all_orders(self.config.instrument_id)
        self._submit_stop(exit_side, stop_price, quantity)
        self._submit_limit(exit_side, limit_price, quantity, reduce_only=True)

    def _position_side(self) -> Signal:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return LONG
        if self.portfolio.is_net_short(self.config.instrument_id):
            return SHORT
        return FLAT

    def _open_position_values(self) -> tuple[float, float]:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0, 0.0
        quantity = sum(position.quantity.as_double() for position in positions)
        weighted_entry = sum(
            position.quantity.as_double() * float(position.avg_px_open)
            for position in positions
        )
        return quantity, weighted_entry / quantity

    def _submit_limit(
        self,
        side: OrderSide,
        raw_price: float,
        raw_quantity: float,
        *,
        reduce_only: bool,
    ) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
            price = self.instrument.make_price(raw_price)
        except ValueError:
            self.log.warning("Order values violate instrument precision")
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=price,
            reduce_only=reduce_only,
        )
        self.submit_order(order)

    def _submit_stop(
        self,
        side: OrderSide,
        raw_price: float,
        raw_quantity: float,
    ) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
            trigger_price = self.instrument.make_price(raw_price)
        except ValueError:
            self.log.warning("Order values violate instrument precision")
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=True,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.atr.reset()
        self._intra_trade_high = 0.0
        self._intra_trade_low = 0.0
