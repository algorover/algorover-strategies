from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AwesomeOscillatorSlopeStanceFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length_slow: PositiveInt = 34
    length_fast: PositiveInt = 5
    trade_reverse: bool = False
    warmup_days: PositiveInt = 120


class AwesomeOscillatorSlopeStanceFlip(Strategy):
    """Bill Williams Awesome Oscillator sticky stance from AO slope.

    FMZ index 5655 (震荡波动优异指标交易策略Bill-Williams-Awesome-Oscillator-
    Trading-Strategy.md). Executable Pine: AO = SMA(hl2,5) - SMA(hl2,34); sticky
    pos when AO rises (long) or falls (short) versus prior bar. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AwesomeOscillatorSlopeStanceFlipConfig) -> None:
        super().__init__(config)
        if config.length_fast >= config.length_slow:
            raise ValueError("length_fast must be less than length_slow")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_fast = SimpleMovingAverage(int(config.length_fast))
        self._sma_slow = SimpleMovingAverage(int(config.length_slow))
        self._stance = 0
        self._prev_ao: float | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        pos_sig = self._advance(bar, trade=True)
        if pos_sig is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if pos_sig == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif pos_sig == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._sma_fast.update_raw(hl2)
        self._sma_slow.update_raw(hl2)
        if not (self._sma_fast.initialized and self._sma_slow.initialized):
            return None

        ao = float(self._sma_fast.value) - float(self._sma_slow.value)
        if self._prev_ao is None:
            self._prev_ao = ao
            return None

        if ao > self._prev_ao:
            raw_pos = 1
        elif ao < self._prev_ao:
            raw_pos = -1
        else:
            raw_pos = self._stance

        self._prev_ao = ao
        self._stance = raw_pos
        if not trade:
            return None

        pos_sig = raw_pos
        if self.config.trade_reverse:
            pos_sig = -raw_pos if raw_pos != 0 else raw_pos
        return pos_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity is not None else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional is not None else None)
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "actual_notional": minimums.actual_notional, "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError): emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._stance = 0
        self._prev_ao = None
