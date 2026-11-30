from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from math import log
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def population_standard_deviation(values: list[float]) -> float:
    """Return the population standard deviation used by Pine ``ta.stdev``."""
    if not values:
        raise ValueError("values must not be empty")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return sqrt(variance)


def breakout_levels(previous_close: float, log_returns: list[float]) -> tuple[float, float, float]:
    """Return ``(lower, upper, expected_move)`` for the next confirmed bar.

    The annualization factors in the FMZ source cancel algebraically, leaving
    the previous close multiplied by the population deviation of log returns.
    """
    expected_move = previous_close * population_standard_deviation(log_returns)
    return previous_close - expected_move, previous_close + expected_move, expected_move


def breakout_direction(
    *,
    close: float,
    lower: float,
    upper: float,
    moving_average: float,
    use_ma_filter: bool,
) -> OrderSide | None:
    """Return the FMZ breakout side for a confirmed bar, if any."""
    if close > upper and (not use_ma_filter or close > moving_average):
        return OrderSide.BUY
    if close < lower and (not use_ma_filter or close < moving_average):
        return OrderSide.SELL
    return None


def fixed_exit_levels(
    entry_price: float,
    side: OrderSide,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Return ``(stop_price, take_price)`` for the source fixed exit mode."""
    if side == OrderSide.BUY:
        return (
            entry_price * (1.0 - stop_loss_pct / 100.0),
            entry_price * (1.0 + take_profit_pct / 100.0),
        )
    return (
        entry_price * (1.0 + stop_loss_pct / 100.0),
        entry_price * (1.0 - take_profit_pct / 100.0),
    )


def reversal_order_quantity(
    net_position: Decimal,
    side: OrderSide,
    entry_quantity: float,
) -> float:
    """Return an order size that adds normally or reverses to one source entry."""
    is_opposite = (side == OrderSide.BUY and net_position < 0) or (
        side == OrderSide.SELL and net_position > 0
    )
    if is_opposite:
        return abs(float(net_position)) + entry_quantity
    return entry_quantity


@dataclass
class TrailingExitState:
    """Track the source activation distance and trailing watermark."""

    side: OrderSide
    entry_price: float
    distance: float
    watermark: float | None = None

    def update(self, high: float, low: float) -> bool:
        """Consume one bar and return whether its range reaches the trail."""
        if self.side == OrderSide.BUY:
            activation = self.entry_price + self.distance
            if self.watermark is None:
                if high < activation:
                    return False
                self.watermark = high
            else:
                self.watermark = max(self.watermark, high)
            return low <= self.watermark - self.distance

        activation = self.entry_price - self.distance
        if self.watermark is None:
            if low > activation:
                return False
            self.watermark = low
        else:
            self.watermark = min(self.watermark, low)
        return high >= self.watermark + self.distance


def fixed_exit_triggered(
    *,
    high: float,
    low: float,
    stop_price: float,
    take_price: float,
    side: OrderSide,
) -> bool:
    """Return whether a confirmed bar range reaches either fixed exit level."""
    if side == OrderSide.BUY:
        return low <= stop_price or high >= take_price
    return high >= stop_price or low <= take_price


class BlackScholesVolatilityAdjustedBreakoutConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ volatility-adjusted breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    chart_timeframe_minutes: PositiveInt = 1
    volatility_lookback: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    use_ma_filter: bool = True
    ma_length: PositiveInt = 20
    use_trailing_stop: bool = True
    trail_multiplier: PositiveFloat = 1.0
    max_entries: PositiveInt = 5
    warmup_days: PositiveInt = 21


class BlackScholesVolatilityAdjustedBreakout(Strategy):
    """Confirmed-bar port of FMZ strategy 488275.

    Signals use the prior close and the latest complete log-return window.
    Same-side signals add one fixed-size entry up to the source pyramiding cap.
    Opposite signals use NautilusTrader netting to reduce or reverse exposure.
    """

    def __init__(self, config: BlackScholesVolatilityAdjustedBreakoutConfig) -> None:
        super().__init__(config)
        if float(config.order_fraction) * int(config.max_entries) > float(
            config.max_total_exposure_fraction
        ):
            raise ValueError(
                "order_fraction * max_entries must be <= max_total_exposure_fraction",
            )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(config.volatility_lookback + 1, config.ma_length)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._entry_count = 0
        self._risk_signature: tuple[Decimal, float] | None = None
        self._trailing_state: TrailingExitState | None = None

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
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        side, expected_move = self._signal(close)
        self._closes.append(close)
        self._synchronize_entry_count()
        if self._exit_triggered(bar, expected_move):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is None or self._has_pending_orders():
            return
        same_side = self._same_side(side)
        if self._entry_count >= self.config.max_entries and same_side:
            return
        self._submit_entry(side, close)
        self._entry_count = self._entry_count + 1 if same_side else 1

    def _signal(self, close: float) -> tuple[OrderSide | None, float | None]:
        required = max(self.config.volatility_lookback + 1, self.config.ma_length)
        if len(self._closes) < required:
            return None, None
        closes = list(self._closes)
        return_window = closes[-(self.config.volatility_lookback + 1) :]
        log_returns = [
            log(current / previous)
            for previous, current in zip(return_window, return_window[1:])
        ]
        lower, upper, expected_move = breakout_levels(closes[-1], log_returns)
        moving_average = sum(closes[-self.config.ma_length :]) / self.config.ma_length
        return (
            breakout_direction(
                close=close,
                lower=lower,
                upper=upper,
                moving_average=moving_average,
                use_ma_filter=self.config.use_ma_filter,
            ),
            expected_move,
        )

    def _exit_triggered(self, bar: Bar, expected_move: float | None) -> bool:
        net_position = self.portfolio.net_position(self.config.instrument_id)
        if net_position == 0 or expected_move is None:
            self._risk_signature = None
            self._trailing_state = None
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        entry_price = float(positions[0].avg_px_open)
        side = OrderSide.BUY if net_position > 0 else OrderSide.SELL
        high = bar.high.as_double()
        low = bar.low.as_double()
        if not self.config.use_trailing_stop:
            stop_price, take_price = fixed_exit_levels(
                entry_price,
                side,
                float(self.config.stop_loss_pct),
                float(self.config.take_profit_pct),
            )
            return fixed_exit_triggered(
                high=high,
                low=low,
                stop_price=stop_price,
                take_price=take_price,
                side=side,
            )

        signature = (net_position, entry_price)
        distance = expected_move * float(self.config.trail_multiplier)
        if distance <= 0.0:
            return False
        if self._risk_signature != signature or self._trailing_state is None:
            self._risk_signature = signature
            self._trailing_state = TrailingExitState(side, entry_price, distance)
        else:
            self._trailing_state.distance = distance
        return self._trailing_state.update(high, low)

    def _same_side(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_long(self.config.instrument_id)
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _synchronize_entry_count(self) -> None:
        if not self.portfolio.is_net_long(
            self.config.instrument_id
        ) and not self.portfolio.is_net_short(self.config.instrument_id):
            self._entry_count = 0

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        net_position = self.portfolio.net_position(self.config.instrument_id)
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
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            raw_quantity = reversal_order_quantity(net_position, side, decision.raw_quantity)
            quantity = round_order_quantity(
                raw_quantity=raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="black_scholes_volatility_adjusted_breakout",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="black_scholes_volatility_adjusted_breakout",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "submitted_quantity": quantity.as_double(),
                "actual_order_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
                "max_equivalent_leverage": decision.max_equivalent_leverage,
            },
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._entry_count = 0
        self._risk_signature = None
        self._trailing_state = None
