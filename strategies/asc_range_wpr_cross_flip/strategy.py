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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_wpr(highs: deque[float], lows: deque[float], close: float, length: int) -> float:
    window_high = max(highs)
    window_low = min(lows)
    span = window_high - window_low
    if span == 0.0:
        return 0.0
    return -100.0 * (window_high - close) / span


class AscRangeWprCrossFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    asc_length: PositiveInt = 10
    risk: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 24
    warmup_days: PositiveInt = 30


class AscRangeWprCrossFlip(Strategy):
    """Adaptive range Williams %R trend crossover flip.

    FMZ index 5260 (Adaptive-Range-Volatility-Trend-Following-Trading-Strategy.md).
    Range/volatility counters pick WPR length; sticky ``ASC_Trend`` from shifted
    WprAbs thresholds; long on ``crossover(ASC_Trend, 0)``, short on crossunder.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``order_fraction`` replaces
    Pine 100% equity sizing.
    """

    def __init__(self, config: AscRangeWprCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.asc_length < 4:
            raise ValueError("asc_length must be >= 4")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.asc_length)
        risk = int(config.risk)
        self._x1 = 67 + risk
        self._x2 = 33 - risk
        self._range_highs: deque[float] = deque(maxlen=length)
        self._range_lows: deque[float] = deque(maxlen=length)
        self._ranges: deque[float] = deque(maxlen=length)
        self._count_fg: deque[int] = deque(maxlen=length)
        self._count_fg2: deque[int] = deque(maxlen=max(1, length - 3))
        self._closes: deque[float] = deque(maxlen=length + 3)
        self._wpr_hi_lo: dict[int, tuple[deque[float], deque[float]]] = {
            3: (deque(maxlen=3), deque(maxlen=3)),
            4: (deque(maxlen=4), deque(maxlen=4)),
            3 + risk + risk: (
                deque(maxlen=3 + risk + risk),
                deque(maxlen=3 + risk + risk),
            ),
        }
        self._asc_trend = 0
        self._prev_asc_trend = 0
        self._ready = False
        self._entry_price = 0.0
        self._hold_bars = 0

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
        long_sig, short_sig = self._advance(bar, trade=True)
        if not self._ready or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return
        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        self._range_highs.append(high)
        self._range_lows.append(low)
        for hi_deq, lo_deq in self._wpr_hi_lo.values():
            hi_deq.append(high)
            lo_deq.append(low)
        self._closes.append(close)

        if len(self._range_highs) < int(self.config.asc_length):
            return False, False

        rng = max(self._range_highs) - min(self._range_lows)
        self._ranges.append(rng)
        if len(self._ranges) < int(self.config.asc_length):
            return False, False

        avg_range = sum(self._ranges) / len(self._ranges)
        count_fg = 1 if abs(open_ - close) >= avg_range * 2.0 else 0
        self._count_fg.append(count_fg)
        true_count = sum(self._count_fg)
        close_lag3 = self._closes[-4] if len(self._closes) >= 4 else close
        count_fg2 = 1 if abs(close_lag3 - close) >= avg_range * 4.6 else 0
        self._count_fg2.append(count_fg2)
        true_count2 = sum(self._count_fg2)

        wpr3 = _pine_wpr(*self._wpr_hi_lo[3], close, 3)
        wpr4 = _pine_wpr(*self._wpr_hi_lo[4], close, 4)
        wpr_rr_len = 3 + int(self.config.risk) + int(self.config.risk)
        wpr3_rr = _pine_wpr(*self._wpr_hi_lo[wpr_rr_len], close, wpr_rr_len)
        if true_count2 > 0:
            wpr_abs = 100.0 + wpr4
        elif true_count > 0:
            wpr_abs = 100.0 + wpr3
        else:
            wpr_abs = 100.0 + wpr3_rr

        prev_trend = self._asc_trend
        if wpr_abs < self._x2:
            self._asc_trend = -1
        elif wpr_abs > self._x1:
            self._asc_trend = 1

        self._ready = True
        long_sig = _crossed_over(float(prev_trend), 0.0, float(self._asc_trend), 0.0)
        short_sig = _crossed_under(float(prev_trend), 0.0, float(self._asc_trend), 0.0)
        self._prev_asc_trend = self._asc_trend
        if not trade:
            return False, False
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            self._clear_risk_state()
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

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
            self._mark_entry(price)

    def _qty(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="asc-range-wpr-cross-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="asc-range-wpr-cross-flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._range_highs.clear()
        self._range_lows.clear()
        self._ranges.clear()
        self._count_fg.clear()
        self._count_fg2.clear()
        self._closes.clear()
        for hi_deq, lo_deq in self._wpr_hi_lo.values():
            hi_deq.clear()
            lo_deq.clear()
        self._asc_trend = 0
        self._prev_asc_trend = 0
        self._ready = False
        self._clear_risk_state()
