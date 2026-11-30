from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderAdx:
    def __init__(self, period: int) -> None:
        self._period = period
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._plus_dm_sum = 0.0
        self._minus_dm_sum = 0.0
        self._tr_sum = 0.0
        self._plus_di = 0.0
        self._minus_di = 0.0
        self._dx_sum = 0.0
        self._count = 0
        self._dx_count = 0
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return
        up_move = high - self._prev_high
        down_move = self._prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        self._count += 1
        if self._count <= self._period:
            self._plus_dm_sum += plus_dm
            self._minus_dm_sum += minus_dm
            self._tr_sum += tr
            if self._count == self._period:
                self._plus_di = 100.0 * self._plus_dm_sum / self._tr_sum
                self._minus_di = 100.0 * self._minus_dm_sum / self._tr_sum
                di_sum = self._plus_di + self._minus_di
                dx = (
                    100.0 * abs(self._plus_di - self._minus_di) / di_sum if di_sum else 0.0
                )
                self._dx_sum += dx
                self._dx_count = 1
            return
        self._plus_dm_sum = self._plus_dm_sum - self._plus_dm_sum / self._period + plus_dm
        self._minus_dm_sum = self._minus_dm_sum - self._minus_dm_sum / self._period + minus_dm
        self._tr_sum = self._tr_sum - self._tr_sum / self._period + tr
        self._plus_di = 100.0 * self._plus_dm_sum / self._tr_sum
        self._minus_di = 100.0 * self._minus_dm_sum / self._tr_sum
        di_sum = self._plus_di + self._minus_di
        dx = 100.0 * abs(self._plus_di - self._minus_di) / di_sum if di_sum else 0.0
        self._dx_count += 1
        if self._dx_count <= self._period:
            self._dx_sum += dx
            if self._dx_count == self._period:
                self.value = self._dx_sum / self._period
                self.initialized = True
            return
        self.value = ((self._period - 1) * self.value + dx) / self._period
        self.initialized = True


class AdxRsiStochrsiVwapFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    stoch_rsi_period: PositiveInt = 14
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    stoch_oversold: PositiveFloat = 20.0
    stoch_overbought: PositiveFloat = 80.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AdxRsiStochrsiVwapFlip(Strategy):
    """ADX trend filter with RSI, stochastic RSI and VWAP value gate.

    FMZ index 4165 (Multi-Dimensional-Trend-Momentum-Value-Filtering-Trading-Strategy.md).
    Long when ADX>25, RSI<30, stochRSI<20 and close<VWAP; short mirrored above VWAP.
    Source FMZ backtest ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AdxRsiStochrsiVwapFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._adx = _WilderAdx(int(config.adx_period))
        self._rsi_window: deque[float] = deque(maxlen=int(config.stoch_rsi_period))
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._vwap = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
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
        long_sig, short_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._has_pending():
            return
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        self._cum_pv += hlc3 * volume
        self._cum_vol += volume
        if self._cum_vol <= 0.0:
            return None
        self._vwap = self._cum_pv / self._cum_vol
        self._rsi.update_raw(close)
        self._adx.update(high, low, close)
        if not self._rsi.initialized or not self._adx.initialized:
            return None
        rsi = float(self._rsi.value) * 100.0
        self._rsi_window.append(rsi)
        if len(self._rsi_window) < int(self.config.stoch_rsi_period):
            return None
        rsi_min = min(self._rsi_window)
        rsi_max = max(self._rsi_window)
        stoch_rsi = (
            (rsi - rsi_min) / (rsi_max - rsi_min) * 100.0 if rsi_max != rsi_min else 0.0
        )
        adx = self._adx.value
        buy = (
            adx > float(self.config.adx_threshold)
            and rsi < float(self.config.rsi_oversold)
            and stoch_rsi < float(self.config.stoch_oversold)
            and close < self._vwap
        )
        sell = (
            adx > float(self.config.adx_threshold)
            and rsi > float(self.config.rsi_overbought)
            and stoch_rsi > float(self.config.stoch_overbought)
            and close > self._vwap
        )
        if not trade:
            return False, False
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
            emit_order_sizing_rejection(strategy_slug="adx_rsi_stochrsi_vwap_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_rsi_stochrsi_vwap_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._adx = _WilderAdx(int(self.config.adx_period))
        self._rsi_window.clear()
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._vwap = 0.0
