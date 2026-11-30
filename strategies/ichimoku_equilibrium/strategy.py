from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _DonchianMidpoint:
    """Track the midpoint of the highest high and lowest low in a fixed window."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


def _crossed_level(
    previous_level: float,
    previous_close: float,
    level: float,
    close: float,
) -> bool:
    """Match the strict, direction-agnostic crossing test from the FMZ source."""

    return (close > level and previous_level > previous_close) or (
        close < level and previous_level < previous_close
    )


def signal_side(
    *,
    previous_tenkan: float,
    previous_kijun: float,
    previous_close: float,
    tenkan: float,
    kijun: float,
    close: float,
    cloud_thickness: float,
    cloud_threshold: float,
) -> OrderSide | None:
    """Return the FMZ order side after simultaneous close/line crossings.

    The source uses a contrarian direction inside a thin cloud and a trend
    direction when cloud thickness is at least the configured threshold.
    """

    if not _crossed_level(previous_tenkan, previous_close, tenkan, close):
        return None
    if not _crossed_level(previous_kijun, previous_close, kijun, close):
        return None

    if cloud_thickness < cloud_threshold:
        return OrderSide.BUY if close < tenkan else OrderSide.SELL
    return OrderSide.BUY if close > tenkan else OrderSide.SELL


class IchimokuEquilibriumConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 12
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 24
    senkou_b_period: PositiveInt = 51
    displacement: PositiveInt = 24
    cloud_threshold: float = 100.0
    warmup_days: PositiveInt = 4


class IchimokuEquilibrium(Strategy):
    """Trade simultaneous close crosses of Tenkan and Kijun.

    FMZ strategy 55839 samples hourly bars. It buys or sells one unit on every
    qualifying signal, without explicit exits, stops, take-profit orders, or
    position filters. The Hull calculation and displaced cloud values in the
    source do not participate in its order signal, so their parameters remain
    representable while the executable signal preserves that behavior.
    """

    ORDER_QUANTITY = 1.0

    def __init__(self, config: IchimokuEquilibriumConfig) -> None:
        super().__init__(config)
        if config.cloud_threshold < 0:
            raise ValueError("cloud_threshold must be non-negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tenkan = _DonchianMidpoint(int(config.tenkan_period))
        self._kijun = _DonchianMidpoint(int(config.kijun_period))
        self._senkou_b = _DonchianMidpoint(int(config.senkou_b_period))
        self._previous_tenkan: float | None = None
        self._previous_kijun: float | None = None
        self._previous_close: float | None = None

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
        side = self._advance(bar)
        if side is None or self._has_pending_order():
            return
        try:
            quantity = self.instrument.make_qty(self.ORDER_QUANTITY)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _advance(self, bar: Bar) -> OrderSide | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        if self._tenkan.value is None or self._kijun.value is None or self._senkou_b.value is None:
            return None

        tenkan = self._tenkan.value
        kijun = self._kijun.value
        senkou_a = (tenkan + kijun) / 2.0
        cloud_thickness = abs(senkou_a - self._senkou_b.value)
        side = None
        if (
            self._previous_tenkan is not None
            and self._previous_kijun is not None
            and self._previous_close is not None
        ):
            side = signal_side(
                previous_tenkan=self._previous_tenkan,
                previous_kijun=self._previous_kijun,
                previous_close=self._previous_close,
                tenkan=tenkan,
                kijun=kijun,
                close=close,
                cloud_thickness=cloud_thickness,
                cloud_threshold=self.config.cloud_threshold,
            )

        self._previous_tenkan = tenkan
        self._previous_kijun = kijun
        self._previous_close = close
        return side

    def _has_pending_order(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tenkan.reset()
        self._kijun.reset()
        self._senkou_b.reset()
        self._previous_tenkan = None
        self._previous_kijun = None
        self._previous_close = None
