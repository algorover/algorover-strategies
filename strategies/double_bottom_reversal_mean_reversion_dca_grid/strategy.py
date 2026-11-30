from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


@dataclass(frozen=True)
class GridSetup:
    """Prices created by one confirmed source setup."""

    entries: tuple[float, float, float, float]
    stop: float
    target: float


class DoubleBottomState:
    """Evaluate the Pine series expressions on sequential closed bars."""

    def __init__(
        self,
        *,
        atr_length: int,
        reward_multiplier: int,
        volatility_length: int,
        volatility_multiplier: float,
    ) -> None:
        if atr_length <= 0:
            raise ValueError("atr_length must be positive")
        if reward_multiplier <= 0:
            raise ValueError("reward_multiplier must be positive")
        if volatility_length <= 0:
            raise ValueError("volatility_length must be positive")
        if volatility_multiplier <= 0.0:
            raise ValueError("volatility_multiplier must be positive")
        self.atr_length = atr_length
        self.reward_multiplier = reward_multiplier
        self.volatility_length = volatility_length
        self.volatility_multiplier = volatility_multiplier
        history_size = max(atr_length, volatility_length + 1, 3)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._ranges: deque[float] = deque(maxlen=history_size)
        self._bar_count = 0

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        tick_size: float,
        is_flat: bool,
    ) -> GridSetup | None:
        """Consume one bar and return a setup when every Pine condition is true."""
        self._lows.append(low)
        self._ranges.append(high - low)
        self._bar_count += 1
        if (
            not is_flat
            or self._bar_count < self.atr_length
            or len(self._lows) < 3
            or len(self._ranges) < self.volatility_length + 1
        ):
            return None
        previous_low = self._lows[-2]
        if self._lows[-3] != previous_low or previous_low >= low:
            return None

        # The source loop includes indices zero through volatility_length and
        # intentionally divides their sum by volatility_length.
        recent_ranges = tuple(self._ranges)[-(self.volatility_length + 1) :]
        volatility = sum(recent_ranges) * self.volatility_multiplier / self.volatility_length
        stop = previous_low - tick_size
        target = close + (close - stop) * self.reward_multiplier
        return GridSetup(
            entries=(
                previous_low + volatility,
                previous_low + volatility * 0.75,
                previous_low + volatility * 0.5,
                previous_low + volatility * 0.25,
            ),
            stop=stop,
            target=target,
        )

    def reset(self) -> None:
        """Clear all series history."""
        self._lows.clear()
        self._ranges.clear()
        self._bar_count = 0


class DoubleBottomReversalMeanReversionDcaGridConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable defaults from FMZ 442205."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    reward_multiplier: PositiveInt = 5
    volatility_length: PositiveInt = 5
    volatility_multiplier: PositiveFloat = 0.5
    candles_to_wait: PositiveInt = 4
    source_initial_capital: PositiveFloat = 50000.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class DoubleBottomReversalMeanReversionDcaGrid(Strategy):
    """Long-only double-bottom strategy with four expiring limit entries."""

    def __init__(self, config: DoubleBottomReversalMeanReversionDcaGridConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.source = DoubleBottomState(
            atr_length=config.atr_length,
            reward_multiplier=config.reward_multiplier,
            volatility_length=config.volatility_length,
            volatility_multiplier=config.volatility_multiplier,
        )
        self._contracts: float | None = None
        self._bars_since_signal: int | None = None
        self._entry_orders: dict[str, object] = {}
        self._entry_protection: dict[str, tuple[float, float]] = {}
        self._exit_orders: dict[str, object] = {}
        self._exit_siblings: dict[str, str] = {}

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
        close = bar.close.as_double()
        if self._contracts is None:
            # Pine declares this value with var, so it is fixed by the first bar.
            self._contracts = int(self.config.source_initial_capital / close) / 4.0
        setup = self.source.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            tick_size=self.instrument.price_increment.as_double(),
            is_flat=self.portfolio.is_flat(self.config.instrument_id),
        )
        if not allow_orders:
            return
        if setup is not None:
            self._cancel_entry_orders()
            self._submit_grid(setup)
            self._bars_since_signal = 0
            return
        if self._bars_since_signal is not None:
            self._bars_since_signal += 1
            if self._bars_since_signal == self.config.candles_to_wait:
                self._cancel_entry_orders()
                self._bars_since_signal = None

    def _submit_grid(self, setup: GridSetup) -> None:
        """Submit the four equal-sized Pine limit entries."""
        assert self.instrument is not None
        assert self._contracts is not None
        if self._contracts <= 0.0:
            self.log.warning("Source sizing produced a zero quantity")
            return
        try:
            quantity = self.instrument.make_qty(self._contracts, round_down=True)
            stop = self.instrument.make_price(setup.stop)
            target = self.instrument.make_price(setup.target)
        except ValueError:
            self.log.warning("Grid quantity or protection violates instrument precision")
            return
        for entry_price in setup.entries:
            try:
                price = self.instrument.make_price(entry_price)
            except ValueError:
                self.log.warning("Grid entry price violates instrument precision")
                continue
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                price=price,
            )
            client_order_id = str(order.client_order_id)
            self._entry_orders[client_order_id] = order
            self._entry_protection[client_order_id] = (stop.as_double(), target.as_double())
            self.submit_order(order)

    def on_order_filled(self, event) -> None:
        client_order_id = str(event.client_order_id)
        if client_order_id in self._entry_orders:
            self._entry_orders.pop(client_order_id, None)
            protection = self._entry_protection.pop(client_order_id)
            self._submit_exits(
                stop=protection[0],
                target=protection[1],
                fill_quantity=event.last_qty.as_double(),
            )
            return
        sibling_id = self._exit_siblings.pop(client_order_id, None)
        self._exit_orders.pop(client_order_id, None)
        if sibling_id is not None:
            sibling = self._exit_orders.pop(sibling_id, None)
            self._exit_siblings.pop(sibling_id, None)
            if sibling is not None:
                self.cancel_order(sibling)

    def on_order_canceled(self, event) -> None:
        self._forget_order(str(event.client_order_id))

    def on_order_rejected(self, event) -> None:
        self._forget_order(str(event.client_order_id))

    def _forget_order(self, client_order_id: str) -> None:
        self._entry_orders.pop(client_order_id, None)
        self._entry_protection.pop(client_order_id, None)
        sibling_id = self._exit_siblings.pop(client_order_id, None)
        self._exit_orders.pop(client_order_id, None)
        if sibling_id is not None:
            self._exit_siblings.pop(sibling_id, None)

    def _submit_exits(self, *, stop: float, target: float, fill_quantity: float) -> None:
        """Attach one reduce-only stop and target pair to an entry fill."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(fill_quantity, round_down=True)
            stop_price = self.instrument.make_price(stop)
            target_price = self.instrument.make_price(target)
        except ValueError:
            self.log.warning("Exit parameters violate instrument precision")
            return
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        target_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            price=target_price,
            reduce_only=True,
        )
        stop_id = str(stop_order.client_order_id)
        target_id = str(target_order.client_order_id)
        self._exit_orders[stop_id] = stop_order
        self._exit_orders[target_id] = target_order
        self._exit_siblings[stop_id] = target_id
        self._exit_siblings[target_id] = stop_id
        self.submit_order(stop_order)
        self.submit_order(target_order)

    def _cancel_entry_orders(self) -> None:
        for order in tuple(self._entry_orders.values()):
            self.cancel_order(order)
        self._entry_orders.clear()
        self._entry_protection.clear()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.source.reset()
        self._contracts = None
        self._bars_since_signal = None
        self._entry_orders.clear()
        self._entry_protection.clear()
        self._exit_orders.clear()
        self._exit_siblings.clear()
