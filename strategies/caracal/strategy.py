from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import DonchianChannel
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CaracalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Donchian channel breakout with a chandelier ATR trailing stop."""

    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    entry_period: PositiveInt = 20
    atr_period: PositiveInt = 14
    trend_ema_period: PositiveInt = 50
    slope_lookback: PositiveInt = 4
    min_slope_pct: float = 0.15
    use_slope_filter: bool = False
    trail_atr_mult: PositiveFloat = 2.0
    notional_fraction: PositiveFloat = 0.95
    allow_long: bool = False
    allow_short: bool = True
    warmup_days: PositiveInt = 15


class Caracal(Strategy):
    """Four-hour Donchian breakout rider exited by a chandelier trail.

    A position opens when the close breaks the prior ``entry_period`` channel
    extreme on the enabled side. The default research preset rides downside
    breaks only: short the break of the 20-bar low and cover once the best
    close since entry retraces by ``trail_atr_mult`` ATRs. An optional EMA
    slope gate can additionally require the ``trend_ema_period`` EMA to drift
    at least ``min_slope_pct`` percent in the breakout direction over
    ``slope_lookback`` signal bars.
    """

    def __init__(self, config: CaracalConfig) -> None:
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
        self.donchian = DonchianChannel(config.entry_period)
        self.atr = AverageTrueRange(config.atr_period)
        self.ema = ExponentialMovingAverage(config.trend_ema_period)
        self._ema_history: deque[float] = deque(maxlen=config.slope_lookback + 1)
        self._best_close: float | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if not self._is_signal_bar(bar) or self.instrument is None:
            return

        prev_upper = self.donchian.upper
        prev_lower = self.donchian.lower
        prev_ready = self._indicators_ready()
        self._update_indicators(bar)
        if not prev_ready or not self._indicators_ready():
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        close = bar.close.as_double()
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._best_close = max(self._best_close or close, close)
            if close < self._best_close - self.config.trail_atr_mult * self.atr.value:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._best_close = None
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            self._best_close = min(self._best_close or close, close)
            if close > self._best_close + self.config.trail_atr_mult * self.atr.value:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._best_close = None
            return

        self._best_close = None
        if self.config.allow_long and close > prev_upper and self._slope_allows(OrderSide.BUY):
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and close < prev_lower and self._slope_allows(OrderSide.SELL):
            self._enter(OrderSide.SELL, close)

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.donchian.update_raw(high, low)
        self.atr.update_raw(high, low, close)
        self.ema.update_raw(close)
        if self.ema.initialized:
            self._ema_history.append(self.ema.value)

    def _indicators_ready(self) -> bool:
        return (
            self.donchian.initialized
            and self.atr.initialized
            and self.ema.initialized
            and len(self._ema_history) == self._ema_history.maxlen
        )

    def _slope_allows(self, side: OrderSide) -> bool:
        if not self.config.use_slope_filter:
            return True
        if len(self._ema_history) < self._ema_history.maxlen:
            return False
        oldest = self._ema_history[0]
        if oldest == 0.0:
            return False
        slope_pct = (self._ema_history[-1] - oldest) / oldest * 100.0
        if side == OrderSide.BUY:
            return slope_pct >= self.config.min_slope_pct
        return slope_pct <= -self.config.min_slope_pct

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
        self._best_close = price

    def _position_quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="caracal", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="caracal", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.donchian.reset()
        self.atr.reset()
        self.ema.reset()
        self._ema_history.clear()
        self._best_close = None

        return True
