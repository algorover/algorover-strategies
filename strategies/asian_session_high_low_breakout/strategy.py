from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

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


class AsianSessionBreakoutSignal:
    """Track the overnight session and return the source entry direction."""

    def __init__(
        self,
        session_start_hour: int = 19,
        session_end_hour: int = 1,
        offset_hours: int = 3,
        max_trades: int = 100_000,
    ) -> None:
        if not 0 <= session_start_hour <= 23:
            raise ValueError("session_start_hour must be between 0 and 23")
        if not 0 <= session_end_hour <= 23:
            raise ValueError("session_end_hour must be between 0 and 23")
        if offset_hours < 0:
            raise ValueError("offset_hours must not be negative")
        if max_trades <= 0:
            raise ValueError("max_trades must be positive")
        self.session_start_hour = session_start_hour
        self.session_end_hour = session_end_hour
        self.offset_hours = offset_hours
        self.max_trades = max_trades
        self._in_session_previous: bool | None = None
        self._session_low: float | None = None
        self._session_high: float | None = None
        self._asia_low: float | None = None
        self._asia_high: float | None = None
        self._trade_opened = False
        self._trades_opened = 0
        self._last_time: datetime | None = None

    def update(
        self,
        bar_time: datetime,
        high: float,
        low: float,
        close: float,
    ) -> str | None:
        """Consume one completed bar and return LONG, SHORT, or no signal."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if high < low or not low <= close <= high:
            raise ValueError("bar prices must satisfy low <= close <= high")
        utc_time = bar_time.astimezone(timezone.utc)
        if self._last_time is not None and utc_time <= self._last_time:
            raise ValueError("bars must be strictly ordered")

        in_session = (
            utc_time.hour >= self.session_start_hour
            or utc_time.hour < self.session_end_hour
        )
        entering_session = in_session and self._in_session_previous is False
        exiting_session = not in_session and self._in_session_previous is True

        if entering_session:
            self._trade_opened = False
        if in_session:
            self._session_low = low if self._session_low is None else min(self._session_low, low)
            self._session_high = high if self._session_high is None else max(self._session_high, high)
            self._asia_low = self._session_low
            self._asia_high = self._session_high
        if exiting_session:
            self._session_low = None
            self._session_high = None

        self._in_session_previous = in_session
        self._last_time = utc_time
        entry_hour = self.session_end_hour + self.offset_hours
        can_enter = (
            not self._trade_opened
            and self._trades_opened < self.max_trades
            and utc_time.hour >= entry_hour
            and self._asia_low is not None
            and self._asia_high is not None
        )
        # The source intentionally buys below the session low and sells above its high.
        if can_enter and close < self._asia_low:
            self._record_entry()
            return "LONG"
        if can_enter and close > self._asia_high:
            self._record_entry()
            return "SHORT"
        return None

    def _record_entry(self) -> None:
        self._trade_opened = True
        self._trades_opened += 1

    def reset(self) -> None:
        """Clear all session and trade-count state."""
        self._in_session_previous = None
        self._session_low = None
        self._session_high = None
        self._asia_low = None
        self._asia_high = None
        self._trade_opened = False
        self._trades_opened = 0
        self._last_time = None


def bracket_exit_reason(
    side: str,
    bar_open: float,
    high: float,
    low: float,
    reference_close: float,
    stop_distance: float,
    take_profit_distance: float,
) -> str | None:
    """Return the first source exit touched under Pine's assumed intrabar path."""
    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT")
    if stop_distance <= 0 or take_profit_distance <= 0:
        raise ValueError("exit distances must be positive")
    if high < low or not low <= bar_open <= high:
        raise ValueError("bar prices must satisfy low <= open <= high")
    stop = (
        reference_close - stop_distance
        if side == "LONG"
        else reference_close + stop_distance
    )
    take_profit = (
        reference_close + take_profit_distance
        if side == "LONG"
        else reference_close - take_profit_distance
    )
    stop_touched = low <= stop if side == "LONG" else high >= stop
    take_touched = high >= take_profit if side == "LONG" else low <= take_profit
    if stop_touched and take_touched:
        high_first = abs(bar_open - high) < abs(bar_open - low)
        if side == "LONG":
            return "TAKE_PROFIT" if high_first else "STOP_LOSS"
        return "STOP_LOSS" if high_first else "TAKE_PROFIT"
    if stop_touched:
        return "STOP_LOSS"
    if take_touched:
        return "TAKE_PROFIT"
    return None


class AsianSessionHighLowBreakoutConfig(ManagedStrategyConfig, frozen=True):
    """FMZ 446567 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    session_start_hour: int = 19
    session_end_hour: int = 1
    offset_hours: int = 3
    stop_loss_ticks: PositiveInt = 300
    take_profit_ticks: PositiveInt = 300
    max_trades: PositiveInt = 100_000
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AsianSessionHighLowBreakoutStrategy(Strategy):
    """Trade the source session levels with close-anchored stop and profit exits."""

    def __init__(self, config: AsianSessionHighLowBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal = AsianSessionBreakoutSignal(
            session_start_hour=config.session_start_hour,
            session_end_hour=config.session_end_hour,
            offset_hours=config.offset_hours,
            max_trades=int(config.max_trades),
        )
        self._exit_reference_close: float | None = None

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
        assert self.instrument is not None
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        bar_open = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        position_side = self._position_side()
        exit_triggered = False
        if position_side is not None and self._exit_reference_close is not None:
            tick_size = self.instrument.price_increment.as_double()
            exit_triggered = bracket_exit_reason(
                position_side,
                bar_open,
                high,
                low,
                self._exit_reference_close,
                tick_size * int(self.config.stop_loss_ticks),
                tick_size * int(self.config.take_profit_ticks),
            ) is not None
        direction = self.signal.update(bar_time, high, low, close)
        if not allow_orders:
            self._exit_reference_close = close if position_side is not None else None
            return
        if exit_triggered:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._exit_reference_close = None
            return
        if direction is not None and not self._has_pending_orders() and direction != position_side:
            self._submit_entry(direction, price=close, reversing=position_side is not None)
            self._exit_reference_close = close
            return
        self._exit_reference_close = close if position_side is not None else None

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _open_quantity(self) -> float:
        """Return the live net quantity used only to cross zero on a netting venue."""
        return abs(float(self.portfolio.net_position(self.config.instrument_id)))

    @staticmethod
    def _reversal_raw_quantity(
        target_quantity: float,
        *,
        reversing: bool,
        open_quantity: float,
    ) -> float:
        """Add the existing position only when one netting order must cross zero."""
        if reversing:
            return target_quantity + open_quantity
        return target_quantity

    def _submit_entry(self, direction: str, *, price: float, reversing: bool) -> None:
        """Size a managed target and include open size only to cross zero."""
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
            self,
            price,
        )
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
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
            )
            target_quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=target_quantity.as_double(),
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
            exit_quantity = self._open_quantity() if reversing else 0.0
            quantity = round_order_quantity(
                raw_quantity=self._reversal_raw_quantity(
                    target_quantity.as_double(),
                    reversing=reversing,
                    open_quantity=exit_quantity,
                ),
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="asian-session-high-low-breakout",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="asian-session-high-low-breakout",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": target_quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "reversal_exit_quantity": exit_quantity,
                "submitted_quantity": quantity.as_double(),
            },
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._exit_reference_close = None
