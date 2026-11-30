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
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class _WilderAtr:
    """Pine ``ta.atr`` with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._tr_sum = 0.0
        self._count = 0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._previous_close is not None:
            tr = max(tr, abs(high - self._previous_close), abs(low - self._previous_close))
        self._previous_close = close
        if self._count < self.period:
            self._tr_sum += tr
            self._count += 1
            if self._count == self.period:
                self.value = self._tr_sum / self.period
            return
        assert self.value is not None
        self.value = ((self.period - 1) * self.value + tr) / self.period

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._tr_sum = 0.0
        self._count = 0


class AtrRipEmaFilterShortConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 20
    atr_multiplier: PositiveFloat = 1.0
    smooth_period: PositiveInt = 10
    use_ema_filter: bool = True
    ema_period: PositiveInt = 200
    warmup_days: PositiveInt = 250


class AtrRipEmaFilterShort(Strategy):
    """Short when close exceeds smoothed ATR rip line with optional EMA filter.

    FMZ index 5269 (Adaptive-Trend-Following-Multi-Period-ATR-Dynamic-Threshold-Short-Strategy.md).
    Pine: ``shortCondition = close > sma(close + atr*mult, smooth)``; optional
    ``close < ema(200)``; exit ``close < low[1]``. Source ``period: 2d`` →
    ``3-DAY-LAST-EXTERNAL`` (Binance has 3d, not 2d).
    """

    def __init__(self, config: AtrRipEmaFilterShortConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = _WilderAtr(int(config.atr_period))
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._thresholds: deque[float] = deque(maxlen=int(config.smooth_period))
        self._prev_low: float | None = None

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
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        low = bar.low.as_double()
        is_short = self.portfolio.is_net_short(trade_id)

        exit_sig = self._prev_low is not None and close < self._prev_low
        if is_short and exit_sig:
            self.close_all_positions(trade_id, reduce_only=True)

        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        short_sig = state["short"]
        if short_sig and not is_short and not exit_sig:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update(high, low, close)
        self._ema.update_raw(close)
        if not self._atr.initialized:
            self._prev_low = low
            return None

        raw_threshold = close + float(self._atr.value) * float(self.config.atr_multiplier)
        self._thresholds.append(raw_threshold)
        if len(self._thresholds) < int(self.config.smooth_period):
            self._prev_low = low
            return None

        signal_trigger = sum(self._thresholds) / len(self._thresholds)
        short_sig = close > signal_trigger
        if trade and self.config.use_ema_filter:
            if not self._ema.initialized:
                short_sig = False
            else:
                short_sig = short_sig and close < float(self._ema.value)

        self._prev_low = low
        if not trade:
            return None
        return {"short": short_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        equity, gross, reserved = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None), min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="atr-rip-ema-filter-short", error=exc, instrument_id=str(self.config.instrument_id)); return
        emit_order_sizing_approved(strategy_slug="atr-rip-ema-filter-short", instrument_id=str(self.config.instrument_id), context={"quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._ema.reset()
        self._thresholds.clear()
        self._prev_low = None
