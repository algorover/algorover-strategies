from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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


@dataclass(frozen=True)
class PivotLevels:
    """Previous completed weekly pivot values used by the signal bar."""

    r3: float


class WeeklyPivotTracker:
    """Build completed UTC weekly bars from the source bar stream."""

    def __init__(self, factor: float) -> None:
        self.factor = factor
        self._week: tuple[int, int] | None = None
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self._previous: tuple[float, float, float] | None = None

    def update(self, ts_event: int, high: float, low: float, close: float) -> PivotLevels | None:
        """Update aggregation and return levels from the previous completed week."""
        current_week = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).isocalendar()
        week_key = (current_week.year, current_week.week)
        if self._week is None:
            self._start_week(week_key, high, low, close)
            return None
        if week_key != self._week:
            self._previous = (self._high, self._low, self._close)
            self._start_week(week_key, high, low, close)
        else:
            self._high = max(self._high, high)
            self._low = min(self._low, low)
            self._close = close
        if self._previous is None:
            return None
        previous_high, previous_low, previous_close = self._previous
        pivot = (previous_high + previous_low + previous_close) / 3.0
        return PivotLevels(r3=previous_high + self.factor * (pivot - previous_low))

    def reset(self) -> None:
        self._week = None
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self._previous = None

    def _start_week(
        self,
        week_key: tuple[int, int],
        high: float,
        low: float,
        close: float,
    ) -> None:
        self._week = week_key
        self._high = high
        self._low = low
        self._close = close


class BtcBotConfig(ManagedStrategyConfig, frozen=True):
    """Configuration matching the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    factor: PositiveFloat = 2.0
    length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 15.0
    qty_percent1: PositiveFloat = 25.0
    qty_percent2: PositiveFloat = 25.0
    qty_percent3: PositiveFloat = 25.0
    take_profit1_pct: PositiveFloat = 3.0
    take_profit2_pct: PositiveFloat = 5.0
    take_profit3_pct: PositiveFloat = 7.0
    take_profit4_pct: PositiveFloat = 10.0
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 21


class BtcBot(Strategy):
    """Bar-based port of the FMZ BTC-bot Pine strategy."""

    def __init__(self, config: BtcBotConfig) -> None:
        super().__init__(config)
        exit_total = config.qty_percent1 + config.qty_percent2 + config.qty_percent3
        if exit_total >= 100.0:
            raise ValueError("the first three exit percentages must total less than 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.length, ma_type=MovingAverageType.WILDER)
        self._pivot = WeeklyPivotTracker(float(config.factor))
        self._ema: float | None = None
        self._previous_cc: float | None = None
        self._previous_close: float | None = None
        self._previous_delayed_close: float | None = None
        self._previous_r3: float | None = None
        self._entry_price = 0.0
        self._entry_quantity = 0.0
        self._exited_quantity = 0.0
        self._take_profit_stage = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._update_signals(bar)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._manage_position(bar, is_long, long_signal, short_signal)
            return
        self._reset_position_state()
        close = bar.close.as_double()
        if self.config.allow_long and long_signal:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and short_signal:
            self._enter(OrderSide.SELL, close)

    def _update_signals(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        levels = self._pivot.update(bar.ts_event, high, low, close)

        self.rsi.update_raw(close)
        long_signal = False
        if self.rsi.initialized:
            rsi_value = self.rsi.value
            alpha = 2.0 / (float(self.config.length) + 1.0)
            self._ema = rsi_value if self._ema is None else alpha * rsi_value + (1.0 - alpha) * self._ema
            cc = 3.0 * rsi_value - 2.0 * self._ema
            long_signal = self._previous_cc is not None and self._previous_cc <= 0.0 < cc
            self._previous_cc = cc

        short_signal = False
        delayed_close = self._previous_close
        if levels is not None and delayed_close is not None:
            short_signal = (
                self._previous_delayed_close is not None
                and self._previous_r3 is not None
                and self._previous_delayed_close <= self._previous_r3
                and delayed_close > levels.r3
            )
            self._previous_delayed_close = delayed_close
            self._previous_r3 = levels.r3
        self._previous_close = close
        return long_signal, short_signal

    def _manage_position(
        self,
        bar: Bar,
        is_long: bool,
        long_signal: bool,
        short_signal: bool,
    ) -> None:
        entry = self._average_entry() or self._entry_price
        if entry <= 0.0:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        stop_distance = self._rounded_distance(entry, float(self.config.stop_loss_pct))
        stop_hit = low <= entry - stop_distance if is_long else high >= entry + stop_distance
        opposite_signal = short_signal if is_long else long_signal
        if stop_hit or opposite_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        target_pcts = (
            float(self.config.take_profit1_pct),
            float(self.config.take_profit2_pct),
            float(self.config.take_profit3_pct),
            float(self.config.take_profit4_pct),
        )
        reached_stage = self._take_profit_stage
        for index, target_pct in enumerate(target_pcts, start=1):
            distance = self._rounded_distance(entry, target_pct)
            reached = high >= entry + distance if is_long else low <= entry - distance
            if reached:
                reached_stage = index
        if reached_stage > self._take_profit_stage:
            self._submit_partial_exit(is_long, reached_stage)

    def _rounded_distance(self, entry: float, percent: float) -> float:
        assert self.instrument is not None
        tick = self.instrument.price_increment.as_double()
        ticks = round(percent / 100.0 * entry / tick)
        return ticks * tick

    def _submit_partial_exit(self, is_long: bool, reached_stage: int) -> None:
        assert self.instrument is not None
        percentages = (
            float(self.config.qty_percent1),
            float(self.config.qty_percent2),
            float(self.config.qty_percent3),
            100.0
            - float(self.config.qty_percent1)
            - float(self.config.qty_percent2)
            - float(self.config.qty_percent3),
        )
        cumulative = sum(percentages[:reached_stage]) / 100.0
        desired_exited = self._entry_quantity * cumulative
        raw_quantity = max(0.0, desired_exited - self._exited_quantity)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            )
        )
        self._exited_quantity += quantity.as_double()
        self._take_profit_stage = reached_stage

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _quantity(self, price: float):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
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
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="btc-bot",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="btc-bot",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        self._entry_price = price
        self._entry_quantity = quantity.as_double()

    def _reset_position_state(self) -> None:
        self._entry_price = 0.0
        self._entry_quantity = 0.0
        self._exited_quantity = 0.0
        self._take_profit_stage = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._pivot.reset()
        self._ema = None
        self._previous_cc = None
        self._previous_close = None
        self._previous_delayed_close = None
        self._previous_r3 = None
        self._reset_position_state()
