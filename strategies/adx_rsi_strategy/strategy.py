from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


SignalSide = Literal[-1, 0, 1]


class WilderRma:
    """Pine-compatible running moving average seeded by a simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceAdx:
    """Reproduce the source's separate DI-length and ADX-smoothing calculation."""

    def __init__(self, di_length: int, smoothing: int) -> None:
        self._tr = WilderRma(di_length)
        self._plus_dm = WilderRma(di_length)
        self._minus_dm = WilderRma(di_length)
        self._adx = WilderRma(smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
            self._tr.update(true_range)
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            truerange = self._tr.update(true_range)
            up = high - self._previous_high  # type: ignore[operator]
            down = self._previous_low - low  # type: ignore[operator]
            plus_rma = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
            minus_rma = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
            if truerange and plus_rma is not None and minus_rma is not None:
                plus = 100.0 * plus_rma / truerange
                minus = 100.0 * minus_rma / truerange
                denominator = plus + minus
                dx = 100.0 * abs(plus - minus) / (denominator if denominator else 1.0)
                self.value = self._adx.update(dx)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.value = None


def source_signal(
    *,
    rsi: float,
    adx: float,
    oversold: float,
    overbought: float,
    adx_level: float,
    reverse_trades: bool,
    direction: int,
) -> SignalSide:
    """Return -1, 0, or 1 using the exact Pine entry order and direction gate."""
    buy_setup = adx < adx_level and rsi < oversold
    sell_setup = adx < adx_level and rsi > overbought
    long_entry = sell_setup if reverse_trades else buy_setup
    short_entry = buy_setup if reverse_trades else sell_setup
    target: SignalSide = 0
    if long_entry and direction >= 0:
        target = 1
    if short_entry and direction <= 0:
        target = -1
    return target


def source_exit_prices(
    *,
    side: SignalSide,
    average_entry: float,
    swing_low: float,
    swing_high: float,
    atr: float,
    sl_expander: float,
    tp_expander: float,
) -> tuple[float, float]:
    """Return the source stop-loss and take-profit prices in that order."""
    if side == 1:
        stop_loss = swing_low - atr * sl_expander
        take_profit = average_entry + (average_entry - swing_low + atr * tp_expander)
    elif side == -1:
        stop_loss = swing_high + atr * sl_expander
        take_profit = average_entry - (swing_high - average_entry) - atr * tp_expander
    else:
        raise ValueError("side must be -1 or 1")
    return stop_loss, take_profit


class AdxRsiStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric and boolean defaults from FMZ 427989."""

    instrument_id: InstrumentId
    bar_type: BarType
    direction: int = 0
    use_swing_exits: bool = False
    swing_lookback: PositiveInt = 20
    sl_expander: float = 0.0
    tp_expander: float = 0.0
    reverse_trades: bool = True
    rsi_period: PositiveInt = 7
    oversold: float = 30.0
    overbought: float = 80.0
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_level: float = 30.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AdxRsiStrategy(Strategy):
    """Bar-close ADX-RSI strategy with source-inverted entries and optional swing exits."""

    def __init__(self, config: AdxRsiStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self.adx = SourceAdx(config.di_length, config.adx_smoothing)
        self.atr = WilderRma(14)
        self._highs: deque[float] = deque(maxlen=config.swing_lookback)
        self._lows: deque[float] = deque(maxlen=config.swing_lookback)
        self._previous_close: float | None = None
        self._observed_side: SignalSide = 0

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
        self.adx.update(high, low, close)
        true_range = high - low if self._previous_close is None else max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        self.atr.update(true_range)
        self._previous_close = close
        self._highs.append(high)
        self._lows.append(low)
        if not allow_orders or not self.rsi.initialized or not self.adx.initialized:
            return

        current_side = self._current_side()
        if current_side != self._observed_side:
            if current_side == 0:
                self.cancel_all_orders(self.config.instrument_id)
            elif self.config.use_swing_exits:
                self._submit_source_exits(current_side)
            self._observed_side = current_side

        assert self.adx.value is not None
        target = source_signal(
            rsi=self.rsi.value * 100.0,
            adx=self.adx.value,
            oversold=self.config.oversold,
            overbought=self.config.overbought,
            adx_level=self.config.adx_level,
            reverse_trades=self.config.reverse_trades,
            direction=self.config.direction,
        )
        if target == 0 or target == current_side or self._has_inflight_orders():
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._submit_entry(target, current_side, close)

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_entry(self, target: SignalSide, current_side: SignalSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if current_side != 0 and current_side != target else 1.0)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
            instrument_price = self.instrument.make_price(price)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx_rsi_strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_rsi_strategy", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        order = self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity)
        self.submit_order(order)

    def _submit_source_exits(self, side: SignalSide) -> None:
        """Place the fixed stop and limit after the fill bar establishes Pine valuewhen values."""
        assert self.instrument is not None
        if len(self._highs) < self.config.swing_lookback or self.atr.value is None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        stop_loss, take_profit = source_exit_prices(
            side=side,
            average_entry=float(position.avg_px_open),
            swing_low=min(self._lows),
            swing_high=max(self._highs),
            atr=self.atr.value,
            sl_expander=self.config.sl_expander,
            tp_expander=self.config.tp_expander,
        )
        try:
            quantity = self.instrument.make_qty(position.quantity.as_double(), round_down=True)
            stop_price = self.instrument.make_price(stop_loss)
            take_price = self.instrument.make_price(take_profit)
        except ValueError:
            self.log.warning("Source exit prices violate instrument precision")
            return
        exit_side = OrderSide.SELL if side == 1 else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        take_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=take_price,
            reduce_only=True,
        )
        self.submit_order(stop_order)
        self.submit_order(take_order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.adx.reset()
        self.atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._observed_side = 0
