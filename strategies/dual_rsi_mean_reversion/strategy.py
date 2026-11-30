from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _rsi_from_averages(average_gain: float, average_loss: float) -> float:
    """Return the Pine RSI value for Wilder-smoothed gains and losses."""
    if average_loss == 0.0:
        return 100.0
    if average_gain == 0.0:
        return 0.0
    return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


def _entry_signals(
    recent_oversold: tuple[int, ...],
    recent_overbought: tuple[int, ...],
    recent_colors: tuple[int, ...],
    *,
    rsi_signal_bars: int,
    open_color_bars: int,
    use_open_color_filter: bool,
    enable_long: bool,
    enable_short: bool,
) -> tuple[OrderSide, ...]:
    """Return Pine entry calls in their original long-then-short order."""
    if len(recent_oversold) < rsi_signal_bars or len(recent_overbought) < rsi_signal_bars:
        return ()
    long_color_ok = not use_open_color_filter or (
        len(recent_colors) >= open_color_bars
        and all(color == 1 for color in recent_colors[-open_color_bars:])
    )
    short_color_ok = not use_open_color_filter or (
        len(recent_colors) >= open_color_bars
        and all(color == -1 for color in recent_colors[-open_color_bars:])
    )
    signals: list[OrderSide] = []
    if enable_long and long_color_ok and any(recent_oversold[-rsi_signal_bars:]):
        signals.append(OrderSide.BUY)
    if enable_short and short_color_ok and any(recent_overbought[-rsi_signal_bars:]):
        signals.append(OrderSide.SELL)
    return tuple(signals)


class DualRsiMeanReversionConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enable_long: bool = True
    enable_short: bool = True
    capital_percent: float = 100.0
    rsi_period: PositiveInt = 14
    rsi_limit: float = 30.0
    rsi_signal_bars: PositiveInt = 3
    use_open_color_filter: bool = True
    open_color_bars: PositiveInt = 2
    from_year: int = 2018
    from_month: int = 1
    from_day: int = 1
    to_year: int = 2100
    to_month: int = 12
    to_day: int = 31
    max_entries_per_side: PositiveInt = 100
    warmup_days: PositiveInt = 2


class DualRsiMeanReversionStrategy(Strategy):
    """Bar-based port of FMZ strategy 429958.

    The strategy calculates recursive Heikin-Ashi colors and Pine-compatible
    Wilder RSI on completed one-hour bars. A recent oversold RSI observation
    plus consecutive green Heikin-Ashi bars enters long; the mirrored condition
    enters short. Repeated signals add the original fixed quantity, matching
    the source pyramiding limit of 100 entries per side.
    """

    def __init__(self, config: DualRsiMeanReversionConfig) -> None:
        super().__init__(config)
        if not 0.0 < config.capital_percent <= 10000.0:
            raise ValueError("capital_percent must be in (0, 10000]")
        if not 0.0 < config.rsi_limit <= 50.0:
            raise ValueError("rsi_limit must be in (0, 50]")
        self._validate_date_parts(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(int(config.rsi_signal_bars), int(config.open_color_bars))
        self._oversold: deque[int] = deque(maxlen=history_size)
        self._overbought: deque[int] = deque(maxlen=history_size)
        self._colors: deque[int] = deque(maxlen=int(config.open_color_bars))
        self._gain_seed: deque[float] = deque(maxlen=int(config.rsi_period))
        self._loss_seed: deque[float] = deque(maxlen=int(config.rsi_period))
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous_close: float | None = None
        self._previous_ha_open: float | None = None
        self._previous_ha_close: float | None = None
        self._entry_quantity = None
        self._entries_on_side = 0
        self._tracked_side: OrderSide | None = None
        self._was_in_position = False
        self._start_ns = self._date_ns(config.from_year, config.from_month, config.from_day, end=False)
        self._end_ns = self._date_ns(config.to_year, config.to_month, config.to_day, end=True)

    @staticmethod
    def _validate_date_parts(config: DualRsiMeanReversionConfig) -> None:
        try:
            datetime(config.from_year, config.from_month, config.from_day, tzinfo=timezone.utc)
            datetime(config.to_year, config.to_month, config.to_day, tzinfo=timezone.utc)
        except ValueError as exc:
            raise ValueError("invalid trading date boundary") from exc

    @staticmethod
    def _date_ns(year: int, month: int, day: int, *, end: bool) -> int:
        hour, minute, second = (23, 59, 59) if end else (0, 0, 0)
        value = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
        return int(value.timestamp() * 1_000_000_000)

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
        signals = self._advance(bar)
        if bar.ts_event > self._end_ns:
            if self._is_in_position():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if bar.ts_event <= self._start_ns or not signals or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._was_in_position and not in_position:
            self._reset_position_state()
        self._was_in_position = in_position

        for side in signals:
            same_side = (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
            opposite_side = (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long)
            if same_side and self._entries_on_side >= int(self.config.max_entries_per_side):
                continue
            if opposite_side:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entries_on_side = 0
                self._tracked_side = side
            self._submit_entry(side, bar.close.as_double())
            is_long = side == OrderSide.BUY
            is_short = side == OrderSide.SELL

    def _advance(self, bar: Bar) -> tuple[OrderSide, ...]:
        """Advance bar state and return zero, one, or two ordered entry calls."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ha_close = (open_price + high + low + close) / 4.0
        if self._previous_ha_open is None or self._previous_ha_close is None:
            ha_open = (open_price + close) / 2.0
        else:
            ha_open = (self._previous_ha_open + self._previous_ha_close) / 2.0
        self._previous_ha_open = ha_open
        self._previous_ha_close = ha_close
        self._colors.append(1 if ha_close > ha_open else -1 if ha_close < ha_open else 0)

        rsi = self._update_rsi(close)
        if rsi is None:
            return ()
        limit = float(self.config.rsi_limit)
        self._oversold.append(1 if rsi < limit else 0)
        self._overbought.append(1 if rsi > 100.0 - limit else 0)
        return _entry_signals(
            tuple(self._oversold),
            tuple(self._overbought),
            tuple(self._colors),
            rsi_signal_bars=int(self.config.rsi_signal_bars),
            open_color_bars=int(self.config.open_color_bars),
            use_open_color_filter=self.config.use_open_color_filter,
            enable_long=self.config.enable_long,
            enable_short=self.config.enable_short,
        )

    def _update_rsi(self, close: float) -> float | None:
        previous_close = self._previous_close
        self._previous_close = close
        if previous_close is None:
            return None
        change = close - previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        period = int(self.config.rsi_period)
        if self._average_gain is None or self._average_loss is None:
            self._gain_seed.append(gain)
            self._loss_seed.append(loss)
            if len(self._gain_seed) < period:
                return None
            self._average_gain = sum(self._gain_seed) / period
            self._average_loss = sum(self._loss_seed) / period
        else:
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period
        return _rsi_from_averages(self._average_gain, self._average_loss)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        if self._tracked_side != side:
            self._tracked_side = side
            self._entries_on_side = 0
        if self._entry_quantity is None:
            self._entry_quantity = self._calculate_quantity(price)
        if self._entry_quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=self._entry_quantity,
            ),
        )
        self._entries_on_side += 1

    def _calculate_quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw_quantity = balance.as_double() * float(self.config.capital_percent) / 100.0 / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return None

    def _is_in_position(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reset_position_state(self) -> None:
        self._entry_quantity = None
        self._entries_on_side = 0
        self._tracked_side = None
        self._was_in_position = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._oversold.clear()
        self._overbought.clear()
        self._colors.clear()
        self._gain_seed.clear()
        self._loss_seed.clear()
        self._average_gain = None
        self._average_loss = None
        self._previous_close = None
        self._previous_ha_open = None
        self._previous_ha_close = None
        self._reset_position_state()
