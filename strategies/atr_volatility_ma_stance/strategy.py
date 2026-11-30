from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close
        return self.value


class AtrVolatilityMaStanceConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 10
    length_ma: PositiveInt = 26
    trade_reverse: bool = False
    warmup_days: PositiveInt = 30


class AtrVolatilityMaStance(Strategy):
    """ATR RMA vs SMA sticky stance (volatility oscillator).

    FMZ index 3021 (基于价格波动率的跟踪止损策略Volatility-Tracking-Stop-Loss-Strategy.md).
    Executable Pine: ``nRes`` is RMA of ATR, ``xMARes`` is SMA of ``nRes``; sticky
    ``pos`` long when ``nRes < xMARes`` and short when ``nRes > xMARes``. Overview
    trailing-stop narrative is not in executable Pine. Chart TF from backtest header is
    4h (``4-HOUR-LAST-EXTERNAL``). ``notional_fraction`` replaces Pine sizing.

    Changelog 2026-08-13: seed ``nRes`` with ``xATR / Length`` (Pine ``nz(nRes[1], 0)``),
    not raw ATR on the first bar.
    """

    def __init__(self, config: AtrVolatilityMaStanceConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = WilderAtr(int(config.length))
        self._nres: float | None = None
        self._nres_hist: deque[float] = deque(maxlen=int(config.length_ma))
        self._pos = 0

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        atr = self._atr.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if atr is None:
            return

        length = int(self.config.length)
        if self._nres is None:
            self._nres = atr / length
        else:
            self._nres = ((length - 1) * self._nres + atr) / length
        self._nres_hist.append(self._nres)

        if len(self._nres_hist) < int(self.config.length_ma):
            return

        x_ma = sum(self._nres_hist) / len(self._nres_hist)
        if self._nres < x_ma:
            self._pos = 1
        elif self._nres > x_ma:
            self._pos = -1

        possig = self._pos
        if self.config.trade_reverse:
            if possig == 1:
                possig = -1
            elif possig == -1:
                possig = 1

        if not trade or possig == 0 or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if possig == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif possig == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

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
            validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError): emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.value = None
        self._atr._seed.clear()
        self._atr._previous_close = None
        self._nres = None
        self._nres_hist.clear()
        self._pos = 0
