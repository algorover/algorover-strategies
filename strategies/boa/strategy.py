from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BoaConfig(ManagedStrategyConfig, frozen=True):
    """Volatility-squeeze breakdown with an ATR trailing exit."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    bollinger_period: PositiveInt = 20
    bollinger_k: PositiveFloat = 2.0
    width_rank_period: PositiveInt = 120
    squeeze_percentile: PositiveFloat = 0.25
    atr_period: PositiveInt = 14
    trail_atr_multiple: PositiveFloat = 2.0
    max_hold_bars: PositiveInt = 24
    allow_long: bool = False
    allow_short: bool = True
    warmup_days: PositiveInt = 10


class Boa(Strategy):
    """Sell the break that ends a volatility squeeze.

    Bollinger band width is ranked against its own recent history; the
    bottom ``squeeze_percentile`` marks a coiled, low-volatility range where
    resting orders accumulate on both sides. When the next close pierces the
    band that follows such a squeeze, that stored liquidity is taken out at
    once and the move tends to extend. The research preset trades the
    downside break only, because upside exits from a squeeze reverse far
    more often than downside ones in this market. Exits are an ATR trail
    from the best close and a hard ``max_hold_bars`` cap.
    """

    def __init__(self, config: BoaConfig) -> None:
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
        self.bollinger = BollingerBands(config.bollinger_period, config.bollinger_k)
        self.atr = AverageTrueRange(config.atr_period)
        self._width_history: deque[float] = deque(maxlen=config.width_rank_period)
        self._was_squeezed: bool = False
        self._best_close: float | None = None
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

    def _band_width(self) -> float | None:
        middle = self.bollinger.middle
        if not self.bollinger.initialized or middle <= 0.0:
            return None
        return (self.bollinger.upper - self.bollinger.lower) / middle

    def _is_squeezed(self) -> bool:
        if len(self._width_history) < self._width_history.maxlen:
            return False
        current = self._width_history[-1]
        below = sum(1 for value in self._width_history if value <= current)
        return below / len(self._width_history) < self.config.squeeze_percentile

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        width = self._band_width()
        if width is not None:
            self._width_history.append(width)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._update_indicators(data)
            self._was_squeezed = self._is_squeezed()

    def on_bar(self, bar: Bar) -> None:
        if not self._is_signal_bar(bar) or self.instrument is None:
            return

        # The squeeze must be established before the breakout bar prints.
        squeezed_before = self._was_squeezed
        self._update_indicators(bar)
        self._was_squeezed = self._is_squeezed()

        if not self.bollinger.initialized or not self.atr.initialized:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        close = bar.close.as_double()
        atr = self.atr.value
        in_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_short = self.portfolio.is_net_short(self.config.instrument_id)

        if in_long or in_short:
            self._age += 1
            if self._best_close is None:
                self._best_close = close
            if in_long:
                self._best_close = max(self._best_close, close)
                stopped = close < self._best_close - self.config.trail_atr_multiple * atr
            else:
                self._best_close = min(self._best_close, close)
                stopped = close > self._best_close + self.config.trail_atr_multiple * atr
            if stopped or self._age >= self.config.max_hold_bars:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._best_close = None
                self._age = 0
            return

        if not squeezed_before:
            return
        if self.config.allow_short and close < self.bollinger.lower:
            self._enter(OrderSide.SELL, close)
        elif self.config.allow_long and close > self.bollinger.upper:
            self._enter(OrderSide.BUY, close)

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._best_close = price
        self._age = 0

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="boa", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(
            strategy_slug="boa",
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": equity,
                "current_gross_exposure": gross,
                "reserved_open_order_exposure": reserved,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.atr.reset()
        self._width_history.clear()
        self._was_squeezed = False
        self._best_close = None
        self._age = 0
