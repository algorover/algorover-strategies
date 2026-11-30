from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class _WilderAtr:
    """Pine-compatible ATR with raw true-range fallback during warm-up."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if self.value is None:
            self._pending.append(true_range)
            if len(self._pending) < self.length:
                return true_range
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value

        self.value = ((self.length - 1) * self.value + true_range) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._pending.clear()
        self._previous_close = None


class _AtrParabolicSar:
    """FMZ ATR-distance SAR state, which differs from conventional price-gap SAR."""

    def __init__(self, atr_length: int, start: float, increment: float, maximum: float) -> None:
        self._atr = _WilderAtr(atr_length)
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.trend_dir = 0
        self.trend_bars = 0
        self.psar: float | None = None
        self.acceleration: float | None = None
        self.extreme: float | None = None
        self._previous_open: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Advance one closed bar and return exact long and short entry signals."""
        atr = self._atr.update(high, low, close)
        if self._previous_close is None:
            self._remember(open_, high, low, close)
            return False, False

        previous_dir = self.trend_dir
        previous_psar = self.psar
        long_to_short = previous_dir == 1 and previous_psar is not None and close <= previous_psar
        short_to_long = previous_dir == -1 and previous_psar is not None and close >= previous_psar
        first_direction = previous_dir == 0
        trend_change = first_direction or long_to_short or short_to_long

        if first_direction:
            self.trend_dir = 1 if self._previous_close > self._previous_open else -1
        elif long_to_short:
            self.trend_dir = -1
        elif short_to_long:
            self.trend_dir = 1

        if long_to_short:
            self.trend_bars = -1
        elif short_to_long:
            self.trend_bars = 1
        elif self.trend_dir == 1:
            self.trend_bars += 1
        elif self.trend_dir == -1:
            self.trend_bars -= 1

        previous_extreme = self.extreme
        previous_acceleration = self.acceleration
        if trend_change:
            self.acceleration = self._start
        else:
            made_extreme = (
                self.trend_dir == 1
                and previous_extreme is not None
                and high > previous_extreme
            ) or (
                self.trend_dir == -1
                and previous_extreme is not None
                and low < previous_extreme
            )
            if made_extreme:
                assert previous_acceleration is not None
                self.acceleration = min(self._maximum, previous_acceleration + self._increment)
            else:
                self.acceleration = previous_acceleration

        if trend_change:
            self.extreme = high if self.trend_dir == 1 else low
        elif self.trend_dir == 1:
            assert previous_extreme is not None
            self.extreme = max(previous_extreme, high)
        else:
            assert previous_extreme is not None
            self.extreme = min(previous_extreme, low)

        if first_direction:
            self.psar = self._previous_low if self.trend_dir == 1 else self._previous_high
        elif trend_change:
            self.psar = previous_extreme
        else:
            assert previous_psar is not None
            assert self.acceleration is not None
            distance = self.acceleration * atr
            self.psar = previous_psar + distance if self.trend_dir == 1 else previous_psar - distance

        self._remember(open_, high, low, close)
        return self.trend_bars > 0, self.trend_bars < 0

    def _remember(self, open_: float, high: float, low: float, close: float) -> None:
        self._previous_open = open_
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._atr.reset()
        self.trend_dir = 0
        self.trend_bars = 0
        self.psar = None
        self.acceleration = None
        self.extreme = None
        self._previous_open = None
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None


class AtrParabolicSarTrendFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    start: PositiveFloat = 0.02
    increment: PositiveFloat = 0.02
    maximum: PositiveFloat = 0.2
    entry_bars: PositiveInt = 1
    warmup_days: PositiveInt = 2


class AtrParabolicSarTrendFlip(Strategy):
    """Trade the FMZ ATR-scaled parabolic trend on its configured trend bar.

    FMZ strategy 426598 initializes direction from the first candle, advances the
    stop by acceleration times ATR, and reverses direction when close crosses the
    prior stop. An opposite entry reverses the existing net position. Source bars
    are one-hour external last-price bars.
    """

    def __init__(self, config: AtrParabolicSarTrendFlipConfig) -> None:
        super().__init__(config)
        if config.start > config.maximum:
            raise ValueError("start must be <= maximum")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = _AtrParabolicSar(
            int(config.atr_length),
            float(config.start),
            float(config.increment),
            float(config.maximum),
        )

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
        signal = self._advance(bar, trade=True)
        if signal == 0 or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        else:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        long_trend, short_trend = self._state.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not trade:
            return 0
        if long_trend and self._state.trend_bars == int(self.config.entry_bars):
            return 1
        if short_trend and self._state.trend_bars == -int(self.config.entry_bars):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
        assert self.instrument is not None
        equity, gross, reserved = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None), min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="atr-parabolic-sar-trend-flip", error=exc, instrument_id=str(self.config.instrument_id)); return None
        emit_order_sizing_approved(strategy_slug="atr-parabolic-sar-trend-flip", instrument_id=str(self.config.instrument_id), context={"quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._state.reset()
