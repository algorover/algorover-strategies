from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_above(previous_value: float, value: float, previous_level: float, level: float) -> bool:
    """Return whether a value crossed from at-or-below to above a moving level."""
    return previous_value <= previous_level and value > level


def _crossed_below(previous_value: float, value: float, previous_level: float, level: float) -> bool:
    """Return whether a value crossed from at-or-above to below a moving level."""
    return previous_value >= previous_level and value < level


class KeltnerChannelStopLossTakeProfitConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 9
    multiplier: PositiveFloat = 1.0
    source: str = "close"
    use_ema: bool = True
    bands_style: str = "average_true_range"
    atr_length: PositiveInt = 18
    stop_loss_pct: float = 22.0
    take_profit_pct: float = 21.0
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class KeltnerChannelStopLossTakeProfit(Strategy):
    """Trade Keltner breakouts with delayed stop-entry emulation and percent exits.

    The source strategy creates a buy stop one tick above the crossover close and
    a sell stop one tick below it. Pending entries remain active until triggered
    or until the selected source crosses the channel basis in the adverse
    direction. Since this strategy consumes OHLC bars, a pending stop is tested
    against the following bars' high or low before bar-close cancellation logic.
    """

    _SOURCE_NAMES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}
    _BAND_STYLES = {"average_true_range", "true_range", "range"}

    def __init__(self, config: KeltnerChannelStopLossTakeProfitConfig) -> None:
        super().__init__(config)
        if config.source not in self._SOURCE_NAMES:
            raise ValueError(f"Unsupported source: {config.source}")
        if config.bands_style not in self._BAND_STYLES:
            raise ValueError(f"Unsupported bands_style: {config.bands_style}")
        if config.stop_loss_pct < 0 or config.take_profit_pct < 0:
            raise ValueError("stop_loss_pct and take_profit_pct must be non-negative")
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis_values: deque[float] = deque(maxlen=int(config.channel_length))
        self._ema: float | None = None
        self._ema_count = 0
        self._previous_close: float | None = None
        self._range_seed: list[float] = []
        self._range_average: float | None = None
        self._previous_source: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._pending_long_stop: float | None = None
        self._pending_short_stop: float | None = None
        self._entry_price: float | None = None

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
            self._update_channel(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        channel = self._update_channel(bar)
        if channel is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._check_exit(high, low, is_long, is_short):
            return

        if self._pending_long_stop is not None:
            if high >= self._pending_long_stop:
                trigger = self._pending_long_stop
                self._pending_long_stop = None
                self._open(OrderSide.BUY, trigger, is_short)
                return
            if channel["source"] < channel["basis"]:
                self._pending_long_stop = None

        if self._pending_short_stop is not None:
            if low <= self._pending_short_stop:
                trigger = self._pending_short_stop
                self._pending_short_stop = None
                self._open(OrderSide.SELL, trigger, is_long)
                return
            if channel["source"] > channel["basis"]:
                self._pending_short_stop = None

        if self._has_pending_orders() or self._previous_source is None:
            self._remember_channel(channel)
            return

        crossed_upper = _crossed_above(
            self._previous_source,
            channel["source"],
            self._previous_upper,
            channel["upper"],
        )
        crossed_lower = _crossed_below(
            self._previous_source,
            channel["source"],
            self._previous_lower,
            channel["lower"],
        )
        tick = self.instrument.price_increment.as_double()
        if crossed_upper:
            self._pending_long_stop = bar.close.as_double() + tick
        if crossed_lower:
            self._pending_short_stop = bar.close.as_double() - tick
        self._remember_channel(channel)

    def _source_value(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = self.config.source
        if source == "open":
            return open_price
        if source == "high":
            return high
        if source == "low":
            return low
        if source == "hl2":
            return (high + low) / 2.0
        if source == "hlc3":
            return (high + low + close) / 3.0
        if source == "hlcc4":
            return (high + low + close * 2.0) / 4.0
        if source == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return close

    def _update_channel(self, bar: Bar) -> dict[str, float] | None:
        source = self._source_value(bar)
        basis = self._update_basis(source)
        range_average = self._update_range_average(bar)
        if basis is None or range_average is None:
            return None
        width = range_average * float(self.config.multiplier)
        return {"source": source, "basis": basis, "upper": basis + width, "lower": basis - width}

    def _update_basis(self, source: float) -> float | None:
        length = int(self.config.channel_length)
        self._basis_values.append(source)
        if self.config.use_ema:
            self._ema_count += 1
            if self._ema is None:
                self._ema = source
            else:
                alpha = 2.0 / (length + 1.0)
                self._ema = source * alpha + self._ema * (1.0 - alpha)
            return self._ema if self._ema_count >= length else None
        if len(self._basis_values) < length:
            return None
        return sum(self._basis_values) / length

    def _update_range_average(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self.config.bands_style == "range":
            raw_range = high - low
            length = int(self.config.channel_length)
        else:
            if self._previous_close is None:
                raw_range = high - low
            else:
                raw_range = max(high - low, abs(high - self._previous_close), abs(low - self._previous_close))
            length = (
                int(self.config.atr_length)
                if self.config.bands_style == "average_true_range"
                else int(self.config.channel_length)
            )
        self._previous_close = close
        if self._range_average is None:
            self._range_seed.append(raw_range)
            if len(self._range_seed) < length:
                return None
            self._range_average = sum(self._range_seed) / length
        else:
            self._range_average = (self._range_average * (length - 1) + raw_range) / length
        return self._range_average

    def _remember_channel(self, channel: dict[str, float]) -> None:
        self._previous_source = channel["source"]
        self._previous_upper = channel["upper"]
        self._previous_lower = channel["lower"]

    def _open(self, side: OrderSide, reference_price: float, close_opposite: bool) -> None:
        quantity = self._quantity(reference_price)
        if quantity is None:
            return
        if close_opposite:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = reference_price

    def _check_exit(self, high: float, low: float, is_long: bool, is_short: bool) -> bool:
        if self._entry_price is None:
            return False
        take_profit = float(self.config.take_profit_pct) / 100.0
        stop_loss = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            hit = high >= self._entry_price * (1.0 + take_profit) or low <= self._entry_price * (1.0 - stop_loss)
        elif is_short:
            hit = low <= self._entry_price * (1.0 - take_profit) or high >= self._entry_price * (1.0 + stop_loss)
        else:
            return False
        if not hit:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = None
        return True

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw_quantity = balance.as_double() * float(self.config.notional_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._basis_values.clear()
        self._ema = None
        self._ema_count = 0
        self._previous_close = None
        self._range_seed.clear()
        self._range_average = None
        self._previous_source = None
        self._previous_upper = None
        self._previous_lower = None
        self._pending_long_stop = None
        self._pending_short_stop = None
        self._entry_price = None
