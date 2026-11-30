from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class MagpieConfig(StrategyConfig, frozen=True):
    """Daily close-streak exhaustion fade."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    streak_length: PositiveInt = 3
    hold_bars: PositiveInt = 1
    notional_fraction: PositiveFloat = 0.95
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 10


class Magpie(Strategy):
    """Fade runs of same-direction daily closes.

    After ``streak_length`` consecutive lower daily closes the strategy buys
    the overreaction; after the same run of higher closes it sells it. Each
    position is held for ``hold_bars`` signal bars and re-armed if the streak
    is still in place at expiry, so a persistent run keeps the fade on. The
    edge is short-horizon overreaction: forced deleveraging after several
    one-way days snaps back more often than it continues.
    """

    def __init__(self, config: MagpieConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self._prev_close: float | None = None
        self._up_streak: int = 0
        self._down_streak: int = 0
        self._age: int = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def _update_streaks(self, close: float) -> None:
        if self._prev_close is not None:
            if close > self._prev_close:
                self._up_streak += 1
                self._down_streak = 0
            elif close < self._prev_close:
                self._down_streak += 1
                self._up_streak = 0
            else:
                self._up_streak = 0
                self._down_streak = 0
        self._prev_close = close

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._update_streaks(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if not self._is_signal_bar(bar) or self.instrument is None:
            return

        self._update_streaks(bar.close.as_double())
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        fade_long = self.config.allow_long and self._down_streak >= self.config.streak_length
        fade_short = self.config.allow_short and self._up_streak >= self.config.streak_length

        in_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_short = self.portfolio.is_net_short(self.config.instrument_id)
        if in_long or in_short:
            self._age += 1
            rearmed = (in_long and fade_long) or (in_short and fade_short)
            if rearmed:
                self._age = 0
                return
            if self._age >= self.config.hold_bars:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if fade_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif fade_short:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
            return

        equity = balance.as_double()
        multiplier = float(self.instrument.multiplier)
        raw_qty = equity * self.config.notional_fraction / (price * multiplier)
        try:
            quantity = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_qty}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._age = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._up_streak = 0
        self._down_streak = 0
        self._age = 0
