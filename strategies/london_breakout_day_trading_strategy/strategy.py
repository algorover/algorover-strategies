from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def session_contains(minute_of_day: int, start_minute: int, end_minute: int) -> bool:
    """Return whether a UTC minute belongs to a Pine-style half-open session."""
    if not 0 <= minute_of_day < 1_440:
        raise ValueError("minute_of_day must be between 0 and 1439")
    if not 0 <= start_minute < 1_440 or not 0 <= end_minute < 1_440:
        raise ValueError("session boundaries must be between 0 and 1439")
    if start_minute == end_minute:
        return True
    if start_minute < end_minute:
        return start_minute <= minute_of_day < end_minute
    return minute_of_day >= start_minute or minute_of_day < end_minute


class LondonBreakoutSignal:
    """Consume completed bars and return the source LONG or SHORT signal."""

    def __init__(
        self,
        entry_start_minute: int = 240,
        entry_end_minute: int = 300,
        use_heikin_ashi: bool = False,
        allow_long: bool = True,
        allow_short: bool = True,
        monday_enabled: bool = True,
        tuesday_enabled: bool = True,
        wednesday_enabled: bool = True,
        thursday_enabled: bool = True,
        friday_enabled: bool = True,
    ) -> None:
        self.entry_start_minute = entry_start_minute
        self.entry_end_minute = entry_end_minute
        self.use_heikin_ashi = use_heikin_ashi
        self.allow_long = allow_long
        self.allow_short = allow_short
        self.enabled_weekdays = (
            monday_enabled,
            tuesday_enabled,
            wednesday_enabled,
            thursday_enabled,
            friday_enabled,
        )
        self._closes: deque[float] = deque(maxlen=4)
        self._last_time: datetime | None = None

    def update(
        self,
        bar_open_time: datetime,
        bar_open: float,
        high: float,
        low: float,
        close: float,
    ) -> str | None:
        """Return LONG, SHORT, or no signal after recording one completed bar."""
        if bar_open_time.tzinfo is None:
            raise ValueError("bar_open_time must be timezone-aware")
        if high < low or not low <= bar_open <= high or not low <= close <= high:
            raise ValueError("bar prices must satisfy low <= open, close <= high")
        utc_time = bar_open_time.astimezone(timezone.utc)
        if self._last_time is not None and utc_time <= self._last_time:
            raise ValueError("bars must be strictly ordered")
        signal_close = (bar_open + high + low + close) / 4.0 if self.use_heikin_ashi else close
        self._closes.append(signal_close)
        self._last_time = utc_time
        minute_of_day = utc_time.hour * 60 + utc_time.minute
        if (
            len(self._closes) < 4
            or utc_time.weekday() >= 5
            or not self.enabled_weekdays[utc_time.weekday()]
            or not session_contains(
                minute_of_day,
                self.entry_start_minute,
                self.entry_end_minute,
            )
        ):
            return None
        oldest, pivot, previous, current = self._closes
        if self.allow_long and current > previous > pivot and pivot < oldest:
            return "LONG"
        if self.allow_short and current < previous < pivot and pivot > oldest:
            return "SHORT"
        return None

    def reset(self) -> None:
        """Clear accumulated close history."""
        self._closes.clear()
        self._last_time = None


def dynamic_bracket_exit_reason(
    side: str,
    bar_open: float,
    high: float,
    low: float,
    entry_price: float,
    reference_close: float,
    stop_loss: float,
    take_profit: float,
) -> str | None:
    """Return the first exit touched using Pine's prior-close tick distances."""
    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT")
    if entry_price <= 0 or reference_close <= 0:
        raise ValueError("reference prices must be positive")
    if stop_loss <= 0 or take_profit <= 0:
        raise ValueError("exit percentages must be positive")
    if high < low or not low <= bar_open <= high:
        raise ValueError("bar prices must satisfy low <= open <= high")
    stop_distance = reference_close * stop_loss
    profit_distance = reference_close * take_profit
    stop = entry_price - stop_distance if side == "LONG" else entry_price + stop_distance
    profit = entry_price + profit_distance if side == "LONG" else entry_price - profit_distance
    stop_touched = low <= stop if side == "LONG" else high >= stop
    profit_touched = high >= profit if side == "LONG" else low <= profit
    if stop_touched and profit_touched:
        high_first = abs(bar_open - high) < abs(bar_open - low)
        if side == "LONG":
            return "TAKE_PROFIT" if high_first else "STOP_LOSS"
        return "STOP_LOSS" if high_first else "TAKE_PROFIT"
    if stop_touched:
        return "STOP_LOSS"
    if profit_touched:
        return "TAKE_PROFIT"
    return None


class LondonBreakoutDayTradingConfig(StrategyConfig, frozen=True):
    """FMZ 426923 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    entry_start_minute: int = 240
    entry_end_minute: int = 300
    exit_window_start_minute: int = 180
    exit_window_end_minute: int = 540
    use_heikin_ashi: bool = False
    allow_long: bool = True
    allow_short: bool = True
    monday_enabled: bool = True
    tuesday_enabled: bool = True
    wednesday_enabled: bool = True
    thursday_enabled: bool = True
    friday_enabled: bool = True
    stop_loss: PositiveFloat = 0.005
    take_profit: PositiveFloat = 0.005
    quantity: PositiveFloat = 1.0
    bar_interval_minutes: PositiveInt = 30
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class LondonBreakoutDayTradingStrategy(Strategy):
    """Trade the source UTC session pattern with dynamic bracket exits."""

    def __init__(self, config: LondonBreakoutDayTradingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal = LondonBreakoutSignal(
            entry_start_minute=config.entry_start_minute,
            entry_end_minute=config.entry_end_minute,
            use_heikin_ashi=config.use_heikin_ashi,
            allow_long=config.allow_long,
            allow_short=config.allow_short,
            monday_enabled=config.monday_enabled,
            tuesday_enabled=config.tuesday_enabled,
            wednesday_enabled=config.wednesday_enabled,
            thursday_enabled=config.thursday_enabled,
            friday_enabled=config.friday_enabled,
        )
        self._exit_reference_close: float | None = None
        self._submitted_entry_price: float | None = None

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
        event_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        bar_open_time = event_time - timedelta(minutes=int(self.config.bar_interval_minutes))
        bar_open = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        direction = self.signal.update(bar_open_time, bar_open, high, low, close)
        position_side = self._position_side()
        if not allow_orders:
            self._exit_reference_close = close if position_side is not None else None
            return

        minute_of_day = bar_open_time.hour * 60 + bar_open_time.minute
        in_exit_window = session_contains(
            minute_of_day,
            self.config.exit_window_start_minute,
            self.config.exit_window_end_minute,
        )
        if not in_exit_window and position_side is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_state()
            return

        entry_price = self._position_entry_price()
        if (
            position_side is not None
            and entry_price is not None
            and self._exit_reference_close is not None
            and dynamic_bracket_exit_reason(
                position_side,
                bar_open,
                high,
                low,
                entry_price,
                self._exit_reference_close,
                float(self.config.stop_loss),
                float(self.config.take_profit),
            )
            is not None
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_state()
            return

        if direction is not None and not self._has_pending_orders() and direction != position_side:
            self._submit_entry(direction, reversing=position_side is not None)
            self._submitted_entry_price = close
            self._exit_reference_close = close
            return
        self._exit_reference_close = close if position_side is not None else None

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _position_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            return float(positions[0].avg_px_open)
        return self._submitted_entry_price

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: str, *, reversing: bool) -> None:
        """Submit one fixed-size market entry, doubling only for a net reversal."""
        assert self.instrument is not None
        multiplier = 2.0 if reversing else 1.0
        try:
            quantity = self.instrument.make_qty(
                float(self.config.quantity) * multiplier,
                round_down=True,
            )
        except ValueError:
            self.log.warning("Quantity violates instrument precision")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _clear_exit_state(self) -> None:
        self._exit_reference_close = None
        self._submitted_entry_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._clear_exit_state()
