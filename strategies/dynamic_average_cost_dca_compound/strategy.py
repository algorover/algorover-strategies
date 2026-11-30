from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(previous: float, level: float, current: float) -> bool:
    """Return whether a value moved from at or below a level to above it."""
    return previous <= level and current > level


def simple_moving_average(values: list[float], length: int) -> float | None:
    """Return the latest simple moving average, or None during warm-up."""
    if length <= 0 or len(values) < length:
        return None
    return sum(values[-length:]) / length


def wilder_rsi(values: list[float], length: int) -> float | None:
    """Return the latest Wilder RSI using the same recursive averages as Pine ta.rma."""
    if length <= 0 or len(values) <= length:
        return None

    changes = [values[index] - values[index - 1] for index in range(1, len(values))]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    average_gain = sum(gains[:length]) / length
    average_loss = sum(losses[:length]) / length
    for gain, loss in zip(gains[length:], losses[length:]):
        average_gain = (average_gain * (length - 1) + gain) / length
        average_loss = (average_loss * (length - 1) + loss) / length

    if average_loss == 0.0:
        return 100.0
    if average_gain == 0.0:
        return 0.0
    return 100.0 - (100.0 / (1.0 + average_gain / average_loss))


def dca_price_level(
    entry_price: float,
    index: int,
    first_drop_pct: float,
    exponent_scale: float,
) -> float:
    """Return the Pine exponential DCA level for an open-trade index."""
    return entry_price * (1.0 - first_drop_pct / 100.0 * exponent_scale**index)


def leg_take_profit_price(entry_price: float, close: float, take_profit_pct: float) -> float:
    """Return the source's dynamically recalculated per-leg profit target."""
    return entry_price + close * take_profit_pct / 100.0


class DynamicAverageCostDcaCompoundConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 3.0
    close_all_pct: PositiveFloat = 6.0
    max_entries: PositiveInt = 8
    first_dca_drop_pct: PositiveFloat = 2.0
    dca_exponent_scale: PositiveFloat = 1.4
    ma_length: PositiveInt = 100
    rsi_length: PositiveInt = 14
    oversold: PositiveFloat = 29.0
    leverage: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5


class DynamicAverageCostDcaCompound(Strategy):
    """Long-only RSI/SMA entry with exponential DCA and per-leg profit exits.

    FMZ strategy 437666 uses one-hour bars. The first long entry requires RSI
    to cross above the oversold threshold while close is below the SMA. Only
    the next exponential DCA level is active, matching the Pine open-trade
    count. Bar lows approximate limit fills, and bar highs approximate the
    source's per-entry profit orders. The source's so-called stop is an upward
    close-all crossover above the weighted average price, not a downside stop.
    """

    def __init__(self, config: DynamicAverageCostDcaCompoundConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(int(config.ma_length), int(config.rsi_length) + 1) + 2
        self._closes: deque[float] = deque(maxlen=history_size)
        self._previous_rsi: float | None = None
        self._first_entry_price: float | None = None
        self._legs: list[tuple[float, float]] = []
        self._previous_close: float | None = None
        self._previous_close_all_level: float | None = None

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
            self._on_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._on_bar(bar, trade=True)

    def _on_bar(self, bar: Bar, *, trade: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        closes = list(self._closes)
        rsi = wilder_rsi(closes, int(self.config.rsi_length))
        moving_average = simple_moving_average(closes, int(self.config.ma_length))

        entry_signal = (
            rsi is not None
            and self._previous_rsi is not None
            and crossed_over(self._previous_rsi, self.config.oversold, rsi)
            and moving_average is not None
            and close < moving_average
        )

        if trade and not self._has_pending():
            if not self._legs and entry_signal:
                quantity = self._submit_buy(open_price)
                if quantity > 0.0:
                    self._first_entry_price = close
                    self._legs.append((close, quantity))
            elif self._legs:
                if self._should_close_all(close):
                    self._close_everything()
                else:
                    exited = self._exit_profitable_legs(high, close)
                    if not exited:
                        self._maybe_add_dca(low, open_price)

        self._previous_rsi = rsi
        self._previous_close = close
        self._previous_close_all_level = self._close_all_level()

    def _submit_buy(self, price_for_size: float) -> float:
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        equity = balance.as_double() if balance else 0.0
        quote_amount = (equity / int(self.config.max_entries) + 1.0) * self.config.leverage
        raw_quantity = quote_amount / (price_for_size * float(self.instrument.multiplier))
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return 0.0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return quantity.as_double()

    def _maybe_add_dca(self, low: float, price_for_size: float) -> None:
        if self._first_entry_price is None or len(self._legs) >= int(self.config.max_entries):
            return
        level = dca_price_level(
            self._first_entry_price,
            len(self._legs),
            self.config.first_dca_drop_pct,
            self.config.dca_exponent_scale,
        )
        if level <= 1.0 or low > level:
            return
        quantity = self._submit_buy(price_for_size)
        if quantity > 0.0:
            self._legs.append((level, quantity))

    def _exit_profitable_legs(self, high: float, close: float) -> bool:
        assert self.instrument is not None
        profitable = [
            leg
            for leg in self._legs
            if high >= leg_take_profit_price(leg[0], close, self.config.take_profit_pct)
        ]
        if not profitable:
            return False
        raw_quantity = sum(quantity for _, quantity in profitable)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        profitable_ids = {id(leg) for leg in profitable}
        self._legs = [leg for leg in self._legs if id(leg) not in profitable_ids]
        if not self._legs:
            self._reset_cycle()
        return True

    def _weighted_average_entry(self) -> float | None:
        total_quantity = sum(quantity for _, quantity in self._legs)
        if total_quantity <= 0.0:
            return None
        return sum(price * quantity for price, quantity in self._legs) / total_quantity

    def _close_all_level(self) -> float | None:
        average = self._weighted_average_entry()
        if average is None:
            return None
        return average * (1.0 + self.config.close_all_pct / 100.0)

    def _should_close_all(self, close: float) -> bool:
        level = self._close_all_level()
        return (
            level is not None
            and self._previous_close is not None
            and self._previous_close_all_level is not None
            and self._previous_close <= self._previous_close_all_level
            and close > level
        )

    def _close_everything(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_cycle()

    def _reset_cycle(self) -> None:
        self._first_entry_price = None
        self._legs = []
        self._previous_close_all_level = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._previous_rsi = None
        self._first_entry_price = None
        self._legs = []
        self._previous_close = None
        self._previous_close_all_level = None
