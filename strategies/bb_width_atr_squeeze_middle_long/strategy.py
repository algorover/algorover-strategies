from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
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


class BbWidthAtrSqueezeMiddleLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 20
    std_factor: PositiveFloat = 2.0
    atr_lookback: PositiveInt = 14
    bb_percentile: PositiveFloat = 0.25
    atr_percentile: PositiveFloat = 0.30
    middle_tolerance_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class BbWidthAtrSqueezeMiddleLong(Strategy):
    """Low-volatility BB squeeze entry near the middle band.

    FMZ index 4826 (Pivot-Point-Detection-with-Bollinger-Band-Oscillation-Strategy.md).
    Long when BB width is below its rolling percentile threshold, normalized ATR
    is below its percentile threshold, and close is within ``2%`` of the middle
    band. Pine has entry only (no explicit exit). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbWidthAtrSqueezeMiddleLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.lookback)
        self._closes: deque[float] = deque(maxlen=lookback + 2)
        self._bb_widths: deque[float] = deque(maxlen=lookback)
        self._natrs: deque[float] = deque(maxlen=lookback)
        self._prev_close: float | None = None
        self._true_ranges: deque[float] = deque(maxlen=int(config.atr_lookback))
        self._atr: float | None = None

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
        buy = self._advance(bar, trade=True)
        if buy is None or not buy:
            return
        if self._has_pending():
            return
        if self.portfolio.is_net_long(self.config.instrument_id):
            return
        self._enter(OrderSide.BUY, bar.close.as_double())

    def _bands(self) -> tuple[float, float, float, float, float] | None:
        lookback = int(self.config.lookback)
        if len(self._closes) < lookback:
            return None
        window = list(self._closes)[-lookback:]
        ma = sum(window) / lookback
        bb_std = sqrt(sum((x - ma) ** 2 for x in window) / lookback)
        upper = ma + float(self.config.std_factor) * bb_std
        lower = ma - float(self.config.std_factor) * bb_std
        width = (upper - lower) / ma if ma else 0.0
        middle = (upper + lower) / 2.0
        return ma, upper, lower, width, middle

    def _update_atr(self, high: float, low: float, close: float) -> float | None:
        prev = self._prev_close
        tr = high - low
        if prev is not None:
            tr = max(tr, abs(high - prev), abs(low - prev))
        self._prev_close = close
        period = int(self.config.atr_lookback)
        if self._atr is None:
            self._true_ranges.append(tr)
            if len(self._true_ranges) < period:
                return None
            self._atr = sum(self._true_ranges) / period
        else:
            self._atr = (self._atr * (period - 1) + tr) / period
        return self._atr

    def _percentile_threshold(self, values: deque[float], pct: float) -> float | None:
        if len(values) < int(self.config.lookback):
            return None
        window = list(values)
        lo = min(window)
        hi = max(window)
        return lo + (hi - lo) * pct

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        bands = self._bands()
        atr = self._update_atr(high, low, close)
        if bands is None or atr is None:
            return None

        _, upper, lower, bb_width, middle = bands
        natr = atr / close if close else 0.0
        self._bb_widths.append(bb_width)
        self._natrs.append(natr)

        bb_threshold = self._percentile_threshold(
            self._bb_widths,
            float(self.config.bb_percentile),
        )
        atr_threshold = self._percentile_threshold(
            self._natrs,
            float(self.config.atr_percentile),
        )
        if bb_threshold is None or atr_threshold is None:
            return None
        if not trade:
            return None

        tol = float(self.config.middle_tolerance_pct) / 100.0
        sideways = bb_width < bb_threshold
        low_vol = natr < atr_threshold
        near_middle = abs(close - middle) / close < tol if close else False
        return sideways and low_vol and near_middle

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-width-atr-squeeze-middle-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-width-atr-squeeze-middle-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._bb_widths.clear()
        self._natrs.clear()
        self._prev_close = None
        self._true_ranges.clear()
        self._atr = None
