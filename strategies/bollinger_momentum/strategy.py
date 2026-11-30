from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.indicators import IchimokuCloud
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


class BollingerMomentumConfig(ManagedStrategyConfig, frozen=True):
    """Bar-based breakout momentum derived from Jesse's SimpleBollinger example."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    bollinger_period: PositiveInt = 40
    bollinger_k: PositiveFloat = 3.0
    ichimoku_tenkan: PositiveInt = 9
    ichimoku_kijun: PositiveInt = 26
    ichimoku_senkou: PositiveInt = 52
    ichimoku_displacement: PositiveInt = 26
    use_ichimoku: bool = True
    stop_loss_pct: PositiveFloat = 12.0
    allow_short: bool = True
    warmup_days: PositiveInt = 5


class BollingerMomentum(Strategy):
    """Bollinger breakout with an Ichimoku trend filter.

    The default preset uses an hourly variation with wider 40-period bands and
    symmetric shorts. Jesse's original baseline remains reproducible with
    ``bollinger_period=20``, ``bollinger_k=2``, and ``allow_short=False``.
    """

    def __init__(self, config: BollingerMomentumConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self.bollinger = BollingerBands(config.bollinger_period, config.bollinger_k)
        self.ichimoku = IchimokuCloud(
            config.ichimoku_tenkan,
            config.ichimoku_kijun,
            config.ichimoku_senkou,
            config.ichimoku_displacement,
        )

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

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._update_indicators(bar)
        if not self._indicators_ready():
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        close = bar.close.as_double()
        if self.portfolio.is_net_long(self.config.instrument_id):
            if close < self.bollinger.middle or self._loss_exit_hit(close, is_long=True):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            if close > self.bollinger.middle or self._loss_exit_hit(close, is_long=False):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        above_cloud = not self.config.use_ichimoku or (
            close > self.ichimoku.senkou_span_a
            and close > self.ichimoku.senkou_span_b
        )
        below_cloud = not self.config.use_ichimoku or (
            close < self.ichimoku.senkou_span_a
            and close < self.ichimoku.senkou_span_b
        )
        if close > self.bollinger.upper and above_cloud:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and close < self.bollinger.lower and below_cloud:
            self._enter(OrderSide.SELL, close)

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0
        self.bollinger.update_raw(hl2, hl2, hl2)
        self.ichimoku.update_raw(high, low, close)

    def _indicators_ready(self) -> bool:
        return (
            self.bollinger.initialized
            and (
                not self.config.use_ichimoku
                or (
                    self.ichimoku.initialized
                    and self.ichimoku.senkou_span_a != 0.0
                    and self.ichimoku.senkou_span_b != 0.0
                )
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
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
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bollinger-momentum",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bollinger-momentum",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _loss_exit_hit(self, close: float, *, is_long: bool) -> bool:
        entry_price = self._average_entry_price()
        if entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return close <= entry_price * (1.0 - stop_fraction) if is_long else close >= entry_price * (1.0 + stop_fraction)

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.ichimoku.reset()
