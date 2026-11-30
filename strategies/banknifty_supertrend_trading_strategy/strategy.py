from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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


class PineSupertrendState:
    """Reproduce Pine v5 ``ta.supertrend`` direction changes bar by bar."""

    def __init__(self, period: int, factor: float) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        if factor <= 0:
            raise ValueError("Supertrend factor must be positive")
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float, int] | None:
        """Return ``(supertrend, direction)`` or None during ATR warm-up."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close

        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return self.supertrend, direction

    def reset(self) -> None:
        """Clear all rolling values while preserving the configured parameters."""
        self.__init__(self.period, self.factor)


def direction_flip(previous: int | None, current: int) -> str | None:
    """Map Pine direction changes to the original long and short signals."""
    if previous is None or previous == current:
        return None
    if current < previous:
        return "LONG"
    return "SHORT"


class ExitRiskState:
    """Track the fixed and optional trailing exits from the Pine entry call."""

    def __init__(
        self,
        side: str,
        entry_price: float,
        stop_loss_points: float | None,
        trailing_distance: float | None,
    ) -> None:
        if side not in {"LONG", "SHORT"}:
            raise ValueError(f"Unsupported risk side: {side}")
        self.side = side
        self.entry_price = entry_price
        self.stop_loss_points = stop_loss_points
        self.trailing_distance = trailing_distance
        self.best_price = entry_price

    def update(self, high: float, low: float) -> bool:
        """Return whether this completed bar crossed either active exit level."""
        if self.side == "LONG":
            self.best_price = max(self.best_price, high)
            fixed = None if self.stop_loss_points is None else self.entry_price - self.stop_loss_points
            trailing = None if self.trailing_distance is None else self.best_price - self.trailing_distance
            stops = [value for value in (fixed, trailing) if value is not None]
            return bool(stops) and low <= max(stops)

        self.best_price = min(self.best_price, low)
        fixed = None if self.stop_loss_points is None else self.entry_price + self.stop_loss_points
        trailing = None if self.trailing_distance is None else self.best_price + self.trailing_distance
        stops = [value for value in (fixed, trailing) if value is not None]
        return bool(stops) and high >= min(stops)


class BankNiftySupertrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 437044 configuration with the original representable defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 50
    factor: PositiveFloat = 3.0
    delay_bars: PositiveInt = 10
    stop_loss_points: PositiveFloat = 100.0
    trailing_stop_percent: PositiveFloat = 0.1
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    use_stop_loss: bool = True
    use_trailing_stop: bool = True


class BankNiftySupertrendStrategy(Strategy):
    """FMZ 437044 Supertrend reversal strategy on its one-hour source bars.

    The source hard-codes ``inSession`` to true, so its date, session, and delay
    inputs do not alter entries and are intentionally not applied here.
    """

    def __init__(self, config: BankNiftySupertrendStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrend = PineSupertrendState(config.atr_period, config.factor)
        self.previous_direction: int | None = None
        self.risk: ExitRiskState | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        result = self.supertrend.update(high, low, close)
        if result is None:
            return
        _, current_direction = result
        signal = direction_flip(self.previous_direction, current_direction)
        self.previous_direction = current_direction
        if not allow_orders or self._has_pending_orders():
            return

        if self.risk is not None and self.risk.update(high, low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.risk = None
            return
        if signal is not None:
            self._enter(signal, close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, signal: str, close: float) -> None:
        """Submit a Pine-style reversal and replace its attached exit state."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (signal == "LONG" and is_long) or (signal == "SHORT" and is_short):
            return
        reversing = (signal == "LONG" and is_short) or (signal == "SHORT" and is_long)
        quantity = self._entry_quantity(close, reversing=reversing)
        if quantity is None:
            return

        # Pine reads the existing average before submitting the reversal entry.
        prior_average = self._position_average() if reversing else None
        trailing_distance = None
        if self.config.use_trailing_stop and prior_average is not None:
            trailing_distance = prior_average * self.config.trailing_stop_percent
        stop_loss_points = self.config.stop_loss_points if self.config.use_stop_loss else None
        self.risk = ExitRiskState(signal, close, stop_loss_points, trailing_distance)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if signal == "LONG" else OrderSide.SELL,
                quantity=quantity,
            )
        )

    def _entry_quantity(self, price: float, *, reversing: bool):
        assert self.instrument is not None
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
                strategy_size_multiplier=2.0 if reversing else 1.0,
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="banknifty-supertrend-trading-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="banknifty-supertrend-trading-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "reversing": reversing,
            },
        )
        return quantity

    def _position_average(self) -> float | None:
        """Return the existing net position average read by Pine before reversal."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.supertrend.reset()
        self.previous_direction = None
        self.risk = None
