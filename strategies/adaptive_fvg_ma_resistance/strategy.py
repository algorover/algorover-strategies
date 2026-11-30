from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


@dataclass(frozen=True)
class SignalLevels:
    """Return a signal direction with its close-based stop and resistance target."""

    direction: str
    stop_price: float
    take_profit_price: float


def update_fvg(
    previous_low: float | None,
    previous_high: float | None,
    *,
    current_low: float,
    current_high: float,
    previous_close: float,
    high_two_bars_ago: float,
    low_two_bars_ago: float,
) -> tuple[float | None, float | None]:
    """Return persistent FVG bounds after applying the original three-bar rules."""
    bull_fvg = current_low > high_two_bars_ago and previous_close > high_two_bars_ago
    bear_fvg = current_high < low_two_bars_ago and previous_close < low_two_bars_ago
    if bull_fvg:
        return low_two_bars_ago, current_high
    if bear_fvg:
        return current_low, high_two_bars_ago
    return previous_low, previous_high


def signal_levels(
    *,
    current_open: float,
    current_close: float,
    previous_open: float,
    previous_close: float,
    moving_average: float,
    fvg_low: float | None,
    fvg_high: float | None,
    resistance: float,
    stop_loss_percent: float,
) -> SignalLevels | None:
    """Return the original reversal signal and its fixed entry-time exit levels."""
    if fvg_low is None or fvg_high is None:
        return None

    bullish_reversal = (
        current_close > current_open
        and previous_close < previous_open
        and current_close > fvg_high
    )
    if bullish_reversal and current_close > moving_average:
        return SignalLevels(
            direction="LONG",
            stop_price=current_close * (1.0 - stop_loss_percent / 100.0),
            take_profit_price=resistance,
        )

    bearish_reversal = (
        current_close < current_open
        and previous_close > previous_open
        and current_close < fvg_low
    )
    if bearish_reversal and current_close < moving_average:
        return SignalLevels(
            direction="SHORT",
            stop_price=current_close * (1.0 + stop_loss_percent / 100.0),
            take_profit_price=resistance,
        )
    return None


class AdaptiveFvgMaResistanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily FVG, SMA trend, and resistance strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_percent: PositiveFloat = 2.0
    lookback_period: PositiveInt = 50
    fvg_timeframe_minutes: PositiveInt = 60
    ma_period: PositiveInt = 20
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 52
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class AdaptiveFvgMaResistance(Strategy):
    """Faithful bar-based migration of FMZ strategy 473346."""

    def __init__(self, config: AdaptiveFvgMaResistanceConfig) -> None:
        super().__init__(config)
        if config.fvg_timeframe_minutes != 60:
            raise ValueError("Only the source 60-minute FVG time gate is supported")
        if float(config.order_fraction) > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")

        self.instrument: Instrument | None = None
        self.bars: deque[Bar] = deque(maxlen=max(config.lookback_period, config.ma_period, 3))
        self.fvg_low: float | None = None
        self.fvg_high: float | None = None
        self.pending_reversal: tuple[OrderSide, float, float] | None = None
        self._hold_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_state(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._flatten_if_risk_exit(is_long=is_long, is_short=is_short):
            return

        levels = self._current_signal()
        if levels is None:
            return

        side = OrderSide.BUY if levels.direction == "LONG" else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return

        if is_long or is_short:
            # Pine reverses an opposite position before establishing the new side.
            self.pending_reversal = (side, levels.stop_price, levels.take_profit_price)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if not self._has_orders():
            self._submit_bracket(side, levels.stop_price, levels.take_profit_price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self.pending_reversal is None:
            return
        side, stop_price, take_profit_price = self.pending_reversal
        self.pending_reversal = None
        self._submit_bracket(side, stop_price, take_profit_price)

    def _update_state(self, bar: Bar) -> None:
        self.bars.append(bar)
        if len(self.bars) < 3:
            return
        current = self.bars[-1]
        previous = self.bars[-2]
        two_bars_ago = self.bars[-3]
        self.fvg_low, self.fvg_high = update_fvg(
            self.fvg_low,
            self.fvg_high,
            current_low=current.low.as_double(),
            current_high=current.high.as_double(),
            previous_close=previous.close.as_double(),
            high_two_bars_ago=two_bars_ago.high.as_double(),
            low_two_bars_ago=two_bars_ago.low.as_double(),
        )

    def _current_signal(self) -> SignalLevels | None:
        if len(self.bars) < self.config.ma_period:
            return None
        current = self.bars[-1]
        previous = self.bars[-2]
        moving_average = sum(
            bar.close.as_double() for bar in list(self.bars)[-self.config.ma_period :]
        ) / self.config.ma_period
        resistance = max(
            bar.high.as_double() for bar in list(self.bars)[-self.config.lookback_period :]
        )
        return signal_levels(
            current_open=current.open.as_double(),
            current_close=current.close.as_double(),
            previous_open=previous.open.as_double(),
            previous_close=previous.close.as_double(),
            moving_average=moving_average,
            fvg_low=self.fvg_low,
            fvg_high=self.fvg_high,
            resistance=resistance,
            stop_loss_percent=self.config.stop_loss_percent,
        )

    def _has_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _flatten_if_risk_exit(self, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        self._hold_bars += 1
        if self._hold_bars < int(self.config.max_hold_bars):
            return False
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._hold_bars = 0
        return True

    def _submit_bracket(
        self,
        side: OrderSide,
        stop_price: float,
        take_profit_price: float,
    ) -> None:
        assert self.instrument is not None
        if not self.bars:
            return
        quantity = self._qty(self.bars[-1].close.as_double())
        if quantity is None:
            return
        try:
            stop = self.instrument.make_price(stop_price)
            take_profit = self.instrument.make_price(take_profit_price)
        except ValueError:
            self.log.warning("Configured quantity or calculated price is outside instrument limits")
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=stop,
            tp_price=take_profit,
            tp_post_only=False,
        )
        self._hold_bars = 0

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-fvg-ma-resistance",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-fvg-ma-resistance",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bars.clear()
        self.fvg_low = None
        self.fvg_high = None
        self.pending_reversal = None
        self._hold_bars = 0
