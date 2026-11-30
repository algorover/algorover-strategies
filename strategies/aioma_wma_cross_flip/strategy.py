from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WmaTracker:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.initialized = False
        self.value = 0.0

    def update(self, value: float) -> None:
        self._values.append(value)
        if len(self._values) < self.period:
            self.initialized = False
            return
        weights = range(1, self.period + 1)
        window = list(self._values)
        self.value = sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)
        self.initialized = True

    def reset(self) -> None:
        self._values.clear()
        self.initialized = False
        self.value = 0.0


class AiomaWmaCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    aioma_length: PositiveInt = 14
    wma_length: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 60


class AiomaWmaCrossFlip(Strategy):
    """WMA crossing chained-EMA AIOMA long/short flip.

    FMZ index 5253 (自适应移动平均和加权移动平均交叉交易策略Adaptive-Moving-
    Average-and-Weighted-Moving-Average-Crossover-Trading-Strategy.md). AIOMA is
    ``ema(ema(ema(ema(ema4, len), len), len), len)`` over four nested EMAs of
    close; long on ``crossover(wma, aioma)``, short on ``crossunder``. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-20: logic review; nested EMA AIOMA + WMA cross flip OK.
    """

    def __init__(self, config: AiomaWmaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.aioma_length)
        self._ema1 = ExponentialMovingAverage(length)
        self._ema2 = ExponentialMovingAverage(length)
        self._ema3 = ExponentialMovingAverage(length)
        self._ema4 = ExponentialMovingAverage(length)
        self._aioma = ExponentialMovingAverage(length)
        self._wma = _WmaTracker(int(config.wma_length))
        self._prev_wma: float | None = None
        self._prev_aioma: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending() or (not long_sig and not short_sig):
            return

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _update_aioma(self, close: float) -> float | None:
        self._ema1.update_raw(close)
        if not self._ema1.initialized:
            return None
        self._ema2.update_raw(float(self._ema1.value))
        if not self._ema2.initialized:
            return None
        self._ema3.update_raw(float(self._ema2.value))
        if not self._ema3.initialized:
            return None
        self._ema4.update_raw(float(self._ema3.value))
        if not self._ema4.initialized:
            return None
        self._aioma.update_raw(float(self._ema4.value))
        if not self._aioma.initialized:
            return None
        return float(self._aioma.value)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        aioma = self._update_aioma(close)
        self._wma.update(close)
        long_sig = short_sig = False
        if trade and aioma is not None and self._wma.initialized:
            wma_val = self._wma.value
            if self._prev_wma is not None and self._prev_aioma is not None:
                if self._prev_wma <= self._prev_aioma and wma_val > aioma:
                    long_sig = True
                if self._prev_wma >= self._prev_aioma and wma_val < aioma:
                    short_sig = True
            self._prev_wma = wma_val
            self._prev_aioma = aioma
        elif aioma is not None and self._wma.initialized:
            self._prev_wma = self._wma.value
            self._prev_aioma = aioma
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="aioma_wma_cross_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="aioma_wma_cross_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()
        self._ema3.reset()
        self._ema4.reset()
        self._aioma.reset()
        self._wma.reset()
        self._prev_wma = None
        self._prev_aioma = None
