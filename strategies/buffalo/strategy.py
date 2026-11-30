from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class BuffaloConfig(ManagedStrategyConfig, frozen=True):
    """Volume-thrust momentum with an ATR trailing exit."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    volume_period: PositiveInt = 20
    volume_ratio: PositiveFloat = 2.0
    body_atr_fraction: PositiveFloat = 0.5
    atr_period: PositiveInt = 14
    trail_atr_multiple: PositiveFloat = 2.5
    max_hold_bars: PositiveInt = 12
    allow_short: bool = True
    warmup_days: PositiveInt = 10


class Buffalo(Strategy):
    """Trade the direction of a bar that arrives on abnormal volume.

    A bar whose volume is ``volume_ratio`` times its trailing average and
    whose body spans at least ``body_atr_fraction`` of ATR marks committed
    participation rather than drift, so the strategy enters in the direction
    of that body. The position is held with an ATR trailing stop measured
    from the best close reached and is closed unconditionally after
    ``max_hold_bars`` signal bars, which caps the damage when the thrust was
    a liquidation spike instead of the start of a move.
    """

    def __init__(self, config: BuffaloConfig) -> None:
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
        self.atr = AverageTrueRange(config.atr_period)
        self.volume_average = SimpleMovingAverage(config.volume_period)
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

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self.atr.update_raw(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )
            self.volume_average.update_raw(data.volume.as_double())

    def on_bar(self, bar: Bar) -> None:
        if not self._is_signal_bar(bar) or self.instrument is None:
            return

        close = bar.close.as_double()
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        # The average excludes the bar being tested, so read it before the update.
        average_volume = self.volume_average.value if self.volume_average.initialized else 0.0
        self.volume_average.update_raw(bar.volume.as_double())

        if not self.atr.initialized or average_volume <= 0.0:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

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

        body = close - bar.open.as_double()
        thrust = bar.volume.as_double() > self.config.volume_ratio * average_volume
        committed = abs(body) > self.config.body_atr_fraction * atr
        if not (thrust and committed):
            return
        if body > 0.0:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        assert self.instrument is not None
        order = self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity)
        self.submit_order(order)
        self._best_close = price
        self._age = 0

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="buffalo-volume-thrust", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="buffalo-volume-thrust", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.volume_average.reset()
        self._best_close = None
        self._age = 0
