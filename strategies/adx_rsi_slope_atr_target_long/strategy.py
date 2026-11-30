from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _DmiAdx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        self.plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        self.minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = self.plus_di + self.minus_di
        dx = abs(self.plus_di - self.minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class AdxRsiSlopeAtrTargetLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    adx_threshold: PositiveFloat = 18.0
    rsi_length: PositiveInt = 14
    rsi_sma_length: PositiveInt = 20
    rsi_entry_level: PositiveFloat = 60.0
    atr_length: PositiveInt = 14
    target_atr_mult: PositiveFloat = 2.5
    stop_atr_mult: PositiveFloat = 1.5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 120


class AdxRsiSlopeAtrTargetLong(Strategy):
    """ADX trend and RSI momentum long with ATR profit target and stop.

    FMZ index 3984 (Multi-Indicator-Trend-Momentum-ATR-Target-Trading-Strategy.md).
    Long when ADX above 18, DI+ above DI-, rising ADX, RSI above its SMA with positive
    slope, and RSI crosses above 60. Exit on ATR-based target (2.5x) or stop (1.5x).
    Long-only. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AdxRsiSlopeAtrTargetLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dmi = _DmiAdx(int(config.adx_length), int(config.adx_smooth))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._rsi_history: deque[float] = deque(maxlen=int(config.rsi_sma_length))
        self._prev_adx = 0.0
        self._prev_rsi = 0.0
        self._prev_rsi_for_cross = 0.0
        self._target_price = 0.0
        self._stop_price = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if is_long and self._bracket_hit(high=high, low=low):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        entry_sig = self._advance(bar, trade=True)
        if entry_sig is None or self._has_pending() or is_long:
            return
        if entry_sig and self._atr.initialized:
            atr = float(self._atr.value)
            self._target_price = close + atr * float(self.config.target_atr_mult)
            self._stop_price = close - atr * float(self.config.stop_atr_mult)
            self._enter(close)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._target_price <= 0.0 or self._stop_price <= 0.0:
            return False
        return high >= self._target_price or low <= self._stop_price

    def _clear_brackets(self) -> None:
        self._target_price = 0.0
        self._stop_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._dmi.update(high, low, close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not (self._dmi.initialized and self._rsi.initialized and self._atr.initialized):
            return None
        rsi_val = float(self._rsi.value) * 100.0
        self._rsi_history.append(rsi_val)
        if len(self._rsi_history) < self._rsi_history.maxlen:
            self._prev_adx = self._dmi.adx
            self._prev_rsi = rsi_val
            self._prev_rsi_for_cross = rsi_val
            return None
        rsi_sma = sum(self._rsi_history) / len(self._rsi_history)
        adx_cond = (
            self._dmi.adx > float(self.config.adx_threshold)
            and self._dmi.plus_di > self._dmi.minus_di
            and self._dmi.adx > self._prev_adx
        )
        rsi_cond = rsi_val > rsi_sma and rsi_val > self._prev_rsi
        rsi_cross = self._prev_rsi_for_cross <= float(self.config.rsi_entry_level) < rsi_val
        entry_sig = adx_cond and rsi_cond and rsi_cross
        self._prev_adx = self._dmi.adx
        self._prev_rsi = rsi_val
        self._prev_rsi_for_cross = rsi_val
        return entry_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug="adx_rsi_slope_atr_target_long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="adx_rsi_slope_atr_target_long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi_history.clear()
        self._prev_adx = 0.0
        self._prev_rsi = 0.0
        self._prev_rsi_for_cross = 0.0
        self._clear_brackets()
