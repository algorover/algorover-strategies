from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import floor

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _PMaxUpdate:
    """Signals and sizing ATR produced by one completed source bar."""

    ma_cross_up: bool
    ma_cross_down: bool
    price_cross_up: bool
    price_cross_down: bool
    sizing_atr: float | None


class _WilderAtr:
    """Calculate Pine's Wilder ATR with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close

        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
        else:
            self.value = (
                self.value * (self.period - 1) + true_range
            ) / self.period
        return self.value


class _PMaxSignalModel:
    """Reproduce the source HL2, ZLEMA, ATR, PMax, and crossover state."""

    def __init__(self, atr_period: int, atr_multiplier: float, ma_period: int) -> None:
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.ma_period = ma_period
        self._atr = _WilderAtr(atr_period)
        self._sizing_atr = _WilderAtr(20)
        self._sources: deque[float] = deque(maxlen=ma_period // 2 + 1)
        self._zlema: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1
        self._previous_ma: float | None = None
        self._previous_pmax: float | None = None
        self._previous_source: float | None = None

    def update(self, high: float, low: float, close: float) -> _PMaxUpdate | None:
        source = (high + low) / 2.0
        atr = self._atr.update(high, low, close)
        sizing_atr = self._sizing_atr.update(high, low, close)
        self._sources.append(source)
        lag = self.ma_period // 2
        if len(self._sources) <= lag:
            return None

        zlema_source = source + (source - self._sources[0])
        alpha = 2.0 / (self.ma_period + 1.0)
        if self._zlema is None:
            self._zlema = zlema_source
        else:
            self._zlema = alpha * zlema_source + (1.0 - alpha) * self._zlema
        if atr is None:
            return None

        moving_average = self._zlema
        raw_long_stop = moving_average - self.atr_multiplier * atr
        raw_short_stop = moving_average + self.atr_multiplier * atr
        prior_long_stop = self._long_stop if self._long_stop is not None else raw_long_stop
        prior_short_stop = self._short_stop if self._short_stop is not None else raw_short_stop
        long_stop = (
            max(raw_long_stop, prior_long_stop)
            if moving_average > prior_long_stop
            else raw_long_stop
        )
        short_stop = (
            min(raw_short_stop, prior_short_stop)
            if moving_average < prior_short_stop
            else raw_short_stop
        )
        if self._direction == -1 and moving_average > prior_short_stop:
            self._direction = 1
        elif self._direction == 1 and moving_average < prior_long_stop:
            self._direction = -1
        pmax = long_stop if self._direction == 1 else short_stop

        update = _PMaxUpdate(
            ma_cross_up=self._cross_up(self._previous_ma, self._previous_pmax, moving_average, pmax),
            ma_cross_down=self._cross_down(
                self._previous_ma,
                self._previous_pmax,
                moving_average,
                pmax,
            ),
            price_cross_up=self._cross_up(
                self._previous_source,
                self._previous_pmax,
                source,
                pmax,
            ),
            price_cross_down=self._cross_down(
                self._previous_source,
                self._previous_pmax,
                source,
                pmax,
            ),
            sizing_atr=sizing_atr,
        )
        self._long_stop = long_stop
        self._short_stop = short_stop
        self._previous_ma = moving_average
        self._previous_pmax = pmax
        self._previous_source = source
        return update

    @staticmethod
    def _cross_up(
        previous_left: float | None,
        previous_right: float | None,
        left: float,
        right: float,
    ) -> bool:
        return (
            previous_left is not None
            and previous_right is not None
            and previous_left <= previous_right
            and left > right
        )

    @staticmethod
    def _cross_down(
        previous_left: float | None,
        previous_right: float | None,
        left: float,
        right: float,
    ) -> bool:
        return (
            previous_left is not None
            and previous_right is not None
            and previous_left >= previous_right
            and left < right
        )


class MomentumBreakoutOptimizationConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    ma_period: PositiveInt = 10
    enable_ma_cross_signals: bool = True
    enable_price_cross_signals: bool = False
    use_position_sizing: bool = True
    risk_percent: PositiveFloat = 0.5
    warmup_days: PositiveInt = 1


class MomentumBreakoutOptimization(Strategy):
    """Trade the source PMax crossovers on completed five-minute bars.

    The default moving-average crossover opens long and its opposite crossover
    closes that long. The optional price crossover intentionally opens short and
    its opposite crossover closes the short, matching the source order direction.
    """

    def __init__(self, config: MomentumBreakoutOptimizationConfig) -> None:
        super().__init__(config)
        if config.risk_percent > 100.0:
            raise ValueError("risk_percent must be <= 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._model = _PMaxSignalModel(
            atr_period=int(config.atr_period),
            atr_multiplier=float(config.atr_multiplier),
            ma_period=int(config.ma_period),
        )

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
        update = self._advance(bar)
        if update is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self.config.enable_ma_cross_signals:
            if update.ma_cross_up and not is_long:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._enter(OrderSide.BUY, bar.close.as_double(), update.sizing_atr)
                return
            if update.ma_cross_down and is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if self.config.enable_price_cross_signals:
            if update.price_cross_up and not is_short:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._enter(OrderSide.SELL, bar.close.as_double(), update.sizing_atr)
            elif update.price_cross_down and is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> _PMaxUpdate | None:
        return self._model.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float, sizing_atr: float | None) -> None:
        quantity = self._quantity(price, sizing_atr)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float, sizing_atr: float | None):
        assert self.instrument is not None
        if not self.config.use_position_sizing:
            raw_quantity = 1.0
        else:
            if sizing_atr is None or sizing_atr <= 0.0:
                return None
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            balance = account.balance_total(self.instrument.settlement_currency) if account else None
            if balance is None:
                return None
            risk_equity = balance.as_double() * float(self.config.risk_percent) / 100.0
            atr_currency = sizing_atr * float(self.instrument.multiplier)
            raw_quantity = float(floor(risk_equity / atr_currency))
        if raw_quantity <= 0.0:
            return None
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._model = _PMaxSignalModel(
            atr_period=int(self.config.atr_period),
            atr_multiplier=float(self.config.atr_multiplier),
            ma_period=int(self.config.ma_period),
        )
