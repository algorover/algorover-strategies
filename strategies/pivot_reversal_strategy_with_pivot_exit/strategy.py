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


def confirmed_pivot(
    values: list[float],
    *,
    left_bars: int,
    right_bars: int,
    find_high: bool,
) -> float | None:
    """Return the newly confirmed pivot value from a completed-bar window.

    The candidate is ``right_bars`` positions behind the latest bar. A pivot
    may tie older left-side values, but it must be strictly more extreme than
    newer right-side values so the most recent equal extreme wins.
    """
    window_size = left_bars + right_bars + 1
    if left_bars < 1 or right_bars < 1 or len(values) < window_size:
        return None
    window = values[-window_size:]
    candidate = window[left_bars]
    left = window[:left_bars]
    right = window[left_bars + 1 :]
    if find_high and all(candidate >= value for value in left) and all(
        candidate > value for value in right
    ):
        return candidate
    if not find_high and all(candidate <= value for value in left) and all(
        candidate < value for value in right
    ):
        return candidate
    return None


def loss_exit_hit(
    *,
    close: float,
    entry_price: float,
    is_long: bool,
    loss_exit_percent: float,
) -> bool:
    """Return whether the completed close exceeds the configured loss limit."""
    if close <= 0.0 or entry_price <= 0.0 or loss_exit_percent <= 0.0:
        return False
    if is_long:
        profit_percent = (close - entry_price) / entry_price * 100.0
    else:
        profit_percent = (entry_price - close) / entry_price * 100.0
    return profit_percent < -loss_exit_percent


class PivotReversalStrategyConfig(StrategyConfig, frozen=True):
    """Configuration for confirmed-pivot stop entries and pivot exits."""

    instrument_id: InstrumentId
    bar_type: BarType
    left_bars: PositiveInt = 4
    right_bars: PositiveInt = 2
    loss_exit_percent: PositiveFloat = 30.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 7


class PivotReversalStrategy(Strategy):
    """Trade confirmed pivot breakouts and exit at the next opposite pivot.

    A confirmed pivot high arms a buy stop one instrument tick above the pivot,
    while a confirmed pivot low arms a sell stop one tick below it. Once a
    position exists, the next opposite pivot replaces the corresponding
    reduce-only stop. A completed close beyond the 30 percent source loss limit
    closes the position at market.
    """

    def __init__(self, config: PivotReversalStrategyConfig) -> None:
        super().__init__(config)
        required_bars = config.left_bars + config.right_bars + 1
        required_warmup = config.bar_type.spec.timedelta * required_bars
        if timedelta(days=config.warmup_days) < required_warmup:
            raise ValueError(
                f"warmup_days must cover at least {required_bars} source bars",
            )

        self.instrument: Instrument | None = None
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._long_entry_order = None
        self._short_entry_order = None
        self._pivot_exit_order = None
        self._long_level: float | None = None
        self._short_level: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._record_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._record_bar(bar, trade=True)

    def _record_bar(self, bar: Bar, *, trade: bool) -> None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        keep = self.config.left_bars + self.config.right_bars + 1
        if len(self._highs) > keep:
            del self._highs[:-keep]
            del self._lows[:-keep]

        pivot_high = confirmed_pivot(
            self._highs,
            left_bars=self.config.left_bars,
            right_bars=self.config.right_bars,
            find_high=True,
        )
        pivot_low = confirmed_pivot(
            self._lows,
            left_bars=self.config.left_bars,
            right_bars=self.config.right_bars,
            find_high=False,
        )
        if not trade:
            if pivot_high is not None:
                self._long_level = pivot_high
            if pivot_low is not None:
                self._short_level = pivot_low
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._cancel_entry_orders()
            entry_price = self._average_entry_price()
            if entry_price is not None and loss_exit_hit(
                close=bar.close.as_double(),
                entry_price=entry_price,
                is_long=is_long,
                loss_exit_percent=float(self.config.loss_exit_percent),
            ):
                self._cancel_pivot_exit()
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if is_long and pivot_low is not None:
                self._replace_pivot_exit(OrderSide.SELL, pivot_low - self._tick_size())
            elif is_short and pivot_high is not None:
                self._replace_pivot_exit(OrderSide.BUY, pivot_high + self._tick_size())
            return

        self._cancel_pivot_exit()
        if pivot_high is not None:
            self._long_level = pivot_high
            self._replace_entry(OrderSide.BUY, pivot_high + self._tick_size())
        if pivot_low is not None:
            self._short_level = pivot_low
            self._replace_entry(OrderSide.SELL, pivot_low - self._tick_size())

    def _replace_entry(self, side: OrderSide, trigger: float) -> None:
        attr = "_long_entry_order" if side == OrderSide.BUY else "_short_entry_order"
        self._cancel_tracked_order(attr)
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=self.instrument.make_qty(float(self.config.order_quantity)),
            trigger_price=self.instrument.make_price(trigger),
        )
        setattr(self, attr, order)
        self.submit_order(order)

    def _replace_pivot_exit(self, side: OrderSide, trigger: float) -> None:
        self._cancel_pivot_exit()
        position = self._open_position()
        if position is None:
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=position.quantity,
            trigger_price=self.instrument.make_price(trigger),
            reduce_only=True,
        )
        self._pivot_exit_order = order
        self.submit_order(order, position_id=position.id)

    def _tick_size(self) -> float:
        assert self.instrument is not None
        return self.instrument.price_increment.as_double()

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _average_entry_price(self) -> float | None:
        position = self._open_position()
        return float(position.avg_px_open) if position is not None else None

    def _cancel_tracked_order(self, attr: str) -> None:
        order = getattr(self, attr)
        if order is not None and order.is_open:
            self.cancel_order(order)
        setattr(self, attr, None)

    def _cancel_entry_orders(self) -> None:
        self._cancel_tracked_order("_long_entry_order")
        self._cancel_tracked_order("_short_entry_order")

    def _cancel_pivot_exit(self) -> None:
        self._cancel_tracked_order("_pivot_exit_order")

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._long_entry_order = None
        self._short_entry_order = None
        self._pivot_exit_order = None
        self._long_level = None
        self._short_level = None
