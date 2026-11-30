from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_above(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossover state for two completed values."""
    return previous is not None and current > level and previous <= level


def crossed_below(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossunder state for two completed values."""
    return previous is not None and current < level and previous >= level


def source_signals(
    *,
    previous_rsi: float | None,
    current_rsi: float,
    last_oversold_cross_rsi: float | None,
    last_overbought_cross_rsi: float | None,
    oversold_level: float,
    overbought_level: float,
    entry_oversold: float,
    entry_overbought: float,
) -> tuple[bool, bool, float | None, float | None]:
    """Return long, short, and updated Pine valuewhen states for one bar."""
    if crossed_below(previous_rsi, current_rsi, oversold_level):
        last_oversold_cross_rsi = current_rsi
    if crossed_above(previous_rsi, current_rsi, overbought_level):
        last_overbought_cross_rsi = current_rsi

    long_signal = (
        crossed_above(previous_rsi, current_rsi, entry_oversold)
        and last_oversold_cross_rsi is not None
        and last_oversold_cross_rsi < entry_oversold
    )
    short_signal = (
        crossed_below(previous_rsi, current_rsi, entry_overbought)
        and last_overbought_cross_rsi is not None
        and last_overbought_cross_rsi > entry_overbought
    )
    return long_signal, short_signal, last_oversold_cross_rsi, last_overbought_cross_rsi


def profit_target_price_delta(
    *,
    profit_target_usd: float,
    point_value: float,
    trade_size: float,
    tick_size: float,
) -> float:
    """Convert the source USD target into its Pine tick-based price distance."""
    return profit_target_usd / (point_value * trade_size) * tick_size


class RsiReversalCrossMomentumProfitTargetStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    overbought_level: PositiveFloat = 70.0
    oversold_level: PositiveFloat = 30.0
    entry_overbought: PositiveFloat = 69.0
    entry_oversold: PositiveFloat = 31.0
    profit_target_usd: PositiveFloat = 2000.0
    trade_size: PositiveFloat = 2.0
    point_value: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class RsiReversalCrossMomentumProfitTargetStrategy(Strategy):
    """Bar-close implementation of FMZ strategy 458057."""

    def __init__(self, config: RsiReversalCrossMomentumProfitTargetStrategyConfig) -> None:
        super().__init__(config)
        if not config.oversold_level < config.entry_oversold:
            raise ValueError("oversold_level must be below entry_oversold")
        if not config.entry_overbought < config.overbought_level:
            raise ValueError("entry_overbought must be below overbought_level")

        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.previous_rsi: float | None = None
        self.last_oversold_cross_rsi: float | None = None
        self.last_overbought_cross_rsi: float | None = None
        self.position_quantity = 0.0
        self.position_average_price = 0.0
        self._pending_order_ids: set = set()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_rsi_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._update_rsi_state(bar)
        if not self.rsi.initialized or self._pending_order_ids:
            return

        close_price = bar.close.as_double()
        if self._profit_target_reached(close_price):
            self._submit_target(0.0, "EXIT")
        elif long_signal:
            self._submit_target(self.config.trade_size, "LONG")
        elif short_signal:
            self._submit_target(-self.config.trade_size, "SHORT")

    def _update_rsi_state(self, bar: Bar) -> tuple[bool, bool]:
        """Update RSI and return source entry decisions for a completed bar."""
        self.rsi.update_raw(bar.close.as_double())
        if not self.rsi.initialized:
            self.previous_rsi = None
            return False, False
        current_rsi = self.rsi.value * 100.0
        long_signal, short_signal, oversold_state, overbought_state = source_signals(
            previous_rsi=self.previous_rsi,
            current_rsi=current_rsi,
            last_oversold_cross_rsi=self.last_oversold_cross_rsi,
            last_overbought_cross_rsi=self.last_overbought_cross_rsi,
            oversold_level=self.config.oversold_level,
            overbought_level=self.config.overbought_level,
            entry_oversold=self.config.entry_oversold,
            entry_overbought=self.config.entry_overbought,
        )
        self.previous_rsi = current_rsi
        self.last_oversold_cross_rsi = oversold_state
        self.last_overbought_cross_rsi = overbought_state
        return long_signal, short_signal

    def _profit_target_reached(self, close_price: float) -> bool:
        """Evaluate the source close-price profit target against the average fill."""
        if self.instrument is None or self.position_quantity == 0.0:
            return False
        delta = profit_target_price_delta(
            profit_target_usd=self.config.profit_target_usd,
            point_value=self.config.point_value,
            trade_size=self.config.trade_size,
            tick_size=self.instrument.price_increment.as_double(),
        )
        if self.position_quantity > 0.0:
            return close_price >= self.position_average_price + delta
        return close_price <= self.position_average_price - delta

    def _submit_target(self, target_quantity: float, tag: str) -> None:
        """Submit the market quantity delta needed for an entry, reversal, or exit."""
        assert self.instrument is not None
        delta = target_quantity - self.position_quantity
        if delta == 0.0:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if delta > 0.0 else OrderSide.SELL,
            quantity=self.instrument.make_qty(abs(delta)),
            tags=[tag],
        )
        self._pending_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        """Maintain net quantity and average price after a strategy fill."""
        self._pending_order_ids.discard(event.client_order_id)
        fill_quantity = event.last_qty.as_double()
        signed_fill = fill_quantity if event.order_side == OrderSide.BUY else -fill_quantity
        old_quantity = self.position_quantity
        new_quantity = old_quantity + signed_fill
        fill_price = event.last_px.as_double()

        if new_quantity == 0.0:
            self.position_quantity = 0.0
            self.position_average_price = 0.0
            return
        if old_quantity == 0.0 or old_quantity * new_quantity <= 0.0:
            self.position_average_price = fill_price
        elif old_quantity * signed_fill > 0.0:
            old_cost = abs(old_quantity) * self.position_average_price
            self.position_average_price = (old_cost + abs(signed_fill) * fill_price) / abs(new_quantity)
        self.position_quantity = new_quantity

    def on_order_rejected(self, event) -> None:
        self._pending_order_ids.discard(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        self._pending_order_ids.discard(event.client_order_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.previous_rsi = None
        self.last_oversold_cross_rsi = None
        self.last_overbought_cross_rsi = None
        self.position_quantity = 0.0
        self.position_average_price = 0.0
        self._pending_order_ids.clear()
