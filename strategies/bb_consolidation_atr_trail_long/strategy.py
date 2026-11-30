from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._seed.clear()


class BbConsolidationAtrTrailLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    boll_length: PositiveInt = 20
    warmup_days: PositiveInt = 60


class BbConsolidationAtrTrailLong(Strategy):
    """Bollinger/ATR volatility contraction long with ATR trail stop.

    FMZ index 4393 (宽带震荡锁定策略Bollinger-Bands-Consolidation-Strategy.md). Pine
    entry when ``ATR(20)*2 > 2*stdev(close,20)`` and ``sma(ATR*2,20)`` falls; pyramids
    while long. Exit when ``low <= stop`` and (``close > entry_price`` take-profit or
    ``low <= entry_price`` stop-loss); stop trails ``close[1] - ATR*2`` from entry buffer.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine ``pyramiding=1`` caps adds at one
    pyramid layer. Review 2026-08-19: unlimited daily adds while long inflated returns.
    """

    def __init__(self, config: BbConsolidationAtrTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        length = int(config.boll_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=length)
        self._atr = WilderAtr(length)
        self._atr_x2_history: deque[float] = deque(maxlen=length + 2)
        self._prev_close: float | None = None
        self._entry_price = 0.0
        self._trailing_buffer = 0.0
        self._stop_price = 0.0
        self._entry_layers = 0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        entry_signal, close_signal, atr_x2 = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and close_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False

        if self._has_pending():
            return

        if not entry_signal:
            return

        if not is_long:
            self._enter(close)
            self._entry_price = close
            self._trailing_buffer = atr_x2
            self._stop_price = close - self._trailing_buffer
            self._entry_layers = 1
        elif self._entry_layers < 2:
            self._enter(close)
            self._entry_layers = 2

    def _boll_std_x2(self) -> float | None:
        length = int(self.config.boll_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        mean = sum(window) / length
        var = sum((x - mean) ** 2 for x in window) / length
        return 2.0 * sqrt(var)

    def _avg_volat(self) -> tuple[float, float] | None:
        if len(self._atr_x2_history) < int(self.config.boll_length) + 1:
            return None
        values = list(self._atr_x2_history)
        length = int(self.config.boll_length)
        current = sum(values[-length:]) / length
        previous = sum(values[-length - 1 : -1]) / length
        return current, previous

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        atr = self._atr.update(high, low, close)
        if atr is None:
            return None
        atr_x2 = atr * 2.0
        self._atr_x2_history.append(atr_x2)
        boll_std_x2 = self._boll_std_x2()
        avg_pair = self._avg_volat()
        if boll_std_x2 is None or avg_pair is None:
            return None

        avg_volat, avg_volat_prev = avg_pair
        entry_signal = atr_x2 > boll_std_x2 and avg_volat < avg_volat_prev

        close_signal = False
        if trade and self._stop_price > 0.0 and self._prev_close is not None:
            self._stop_price = max(self._stop_price, self._prev_close - self._trailing_buffer)
            if low <= self._stop_price and (
                close > self._entry_price or low <= self._entry_price
            ):
                close_signal = True

        self._prev_close = close
        if not trade:
            return None
        return entry_signal, close_signal, atr_x2

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._trailing_buffer = 0.0
        self._stop_price = 0.0
        self._entry_layers = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-consolidation-atr-trail-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-consolidation-atr-trail-long', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self._atr_x2_history.clear()
        self._prev_close = None
        self._entry_price = 0.0
        self._trailing_buffer = 0.0
        self._stop_price = 0.0
        self._entry_layers = 0
