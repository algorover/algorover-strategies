from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AKDualRSIBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from the FMZ source."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 2
    fast_sma_period: PositiveInt = 5
    slow_sma_period: PositiveInt = 200
    rsi_oversold: PositiveFloat = 5.0
    rsi_overbought: PositiveFloat = 90.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 9


class AKDualRSIBreakout(Strategy):
    """Trade reversals inside the gap between the fast and slow averages.

    A long requires price above the slow average, below the fast average, and
    RSI below the oversold threshold. A short uses the exact inverse setup.
    Each side exits only after price crosses back through the fast average.
    """

    def __init__(self, config: AKDualRSIBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period)
        self.fast_sma = SimpleMovingAverage(config.fast_sma_period)
        self.slow_sma = SimpleMovingAverage(config.slow_sma_period)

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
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
            if close > self.fast_sma.value:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            if close < self.fast_sma.value:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = self._entry_side(
            close=close,
            fast_sma=self.fast_sma.value,
            slow_sma=self.slow_sma.value,
            rsi=self.rsi.value,
            oversold=self.config.rsi_oversold,
            overbought=self.config.rsi_overbought,
        )
        if side is not None:
            self._enter(side, bar.close.as_double())

    @staticmethod
    def _entry_side(
        *,
        close: float,
        fast_sma: float,
        slow_sma: float,
        rsi: float,
        oversold: float,
        overbought: float,
    ) -> OrderSide | None:
        """Return the source-aligned entry side, or ``None`` without a signal."""

        if close > slow_sma and close < fast_sma and rsi < oversold:
            return OrderSide.BUY
        if close < slow_sma and close > fast_sma and rsi > overbought:
            return OrderSide.SELL
        return None

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        self.fast_sma.update_raw(close)
        self.slow_sma.update_raw(close)

    def _indicators_ready(self) -> bool:
        return self.rsi.initialized and self.fast_sma.initialized and self.slow_sma.initialized

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ak_dual_rsi_breakout", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="ak_dual_rsi_breakout", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.fast_sma.reset()
        self.slow_sma.reset()
