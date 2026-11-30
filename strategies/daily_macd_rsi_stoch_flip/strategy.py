from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class DailyMacdRsiStochFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_threshold: PositiveFloat = 30.0
    rsi_length: PositiveInt = 4
    stoch_rsi_length: PositiveInt = 8
    stoch_rsi_smooth: PositiveInt = 4
    stoch_sell_threshold: PositiveFloat = 57.0
    norm_sma_length: PositiveInt = 14
    dma_signal_threshold: float = -1.0
    macd_fast: PositiveInt = 11
    macd_slow: PositiveInt = 18
    macd_signal: PositiveInt = 6
    macd_signal_threshold: float = -2.0
    long_stop_pct: PositiveFloat = 5.0
    short_stop_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.33
    warmup_days: PositiveInt = 60


class DailyMacdRsiStochFlip(Strategy):
    """Daily MACD histogram, RSI, Stoch RSI, and DMA threshold flip strategy.

    FMZ index 3297 (Multi-Indicator-Bitcoin-Daily-Trading-Strategy.md).
    Executable Pine: long when (MACD delta crosses -2 or RSI crosses 30) and Stoch RSI
    k < 57; short when delta crosses under 0 or (close-norm SMA crosses -1 with k > 57).
    Percent stop-loss brackets on both legs. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine date filter omitted (always-on). ``order_fraction``
    replaces Pine percent-of-equity sizing.
    Changelog 2026-08-14: ``dma_signal_threshold`` / ``macd_signal_threshold`` typed as
    float (Pine defaults -1 / -2; PositiveFloat rejected signed values).
    """

    def __init__(self, config: DailyMacdRsiStochFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not all(0.1 <= x < 100 for x in (config.long_stop_pct, config.short_stop_pct)):
            raise ValueError("stop percentages must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_rsi_length) + 4)
        self._stoch_k_hist: deque[float] = deque(maxlen=int(config.stoch_rsi_smooth))
        self._norm = SimpleMovingAverage(int(config.norm_sma_length))
        self._prev_delta: float | None = None
        self._prev_rs: float | None = None
        self._prev_threshold: float | None = None
        self._stop_price = 0.0
        self._exit_pending = False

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
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        long_sig, short_sig = signals or (False, False)
        stop_hit = ((is_long and bar.low.as_double() <= self._stop_price)
                    or (is_short and bar.high.as_double() >= self._stop_price))
        opposite = (is_long and short_sig) or (is_short and long_sig)
        if (is_long or is_short) and (
            self._exit_pending or self._stop_price <= 0.0 or stop_hit or opposite
        ):
            self._exit_pending = True
            if not self._has_pending():
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending() or is_long or is_short:
            return
        self._exit_pending = False
        self._stop_price = 0.0
        if long_sig:
            self._enter(OrderSide.BUY, close)
        elif short_sig:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        ohlc4 = (bar.open.as_double() + high + low + close) / 4.0

        prev_delta = self._prev_delta
        prev_rs = self._prev_rs
        prev_threshold = self._prev_threshold

        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            return None
        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None
        delta = macd - float(self._macd_signal.value)

        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        rs = float(self._rsi.value) * 100.0
        self._rsi_hist.append(rs)
        stoch_len = int(self.config.stoch_rsi_length)
        if len(self._rsi_hist) < stoch_len:
            return None
        window = list(self._rsi_hist)[-stoch_len:]
        lowest = min(window)
        highest = max(window)
        stoch = 0.0 if highest == lowest else 100.0 * (rs - lowest) / (highest - lowest)
        smooth = int(self.config.stoch_rsi_smooth)
        self._stoch_k_hist.append(stoch)
        if len(self._stoch_k_hist) < smooth:
            return None
        k = sum(list(self._stoch_k_hist)[-smooth:]) / smooth

        self._norm.update_raw(ohlc4)
        if not self._norm.initialized:
            return None
        threshold = close - float(self._norm.value)

        long_sig = short_sig = False
        if prev_delta is not None and prev_rs is not None and prev_threshold is not None:
            long_sig = (
                crossed_over(prev_delta, float(self.config.macd_signal_threshold), delta, float(self.config.macd_signal_threshold))
                or crossed_over(prev_rs, float(self.config.rsi_threshold), rs, float(self.config.rsi_threshold))
            ) and k < float(self.config.stoch_sell_threshold)
            short_sig = crossed_under(prev_delta, 0.0, delta, 0.0) or (
                crossed_under(prev_threshold, float(self.config.dma_signal_threshold), threshold, float(self.config.dma_signal_threshold))
                and k > float(self.config.stoch_sell_threshold)
            )

        self._prev_delta = delta
        self._prev_rs = rs
        self._prev_threshold = threshold
        if not trade:
            return (False, False)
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
        qty = self._qty(price)
        if qty is None:
            return
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - float(self.config.long_stop_pct) / 100.0)
        else:
            self._stop_price = price * (1.0 + float(self.config.short_stop_pct) / 100.0)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="daily-macd-rsi-stoch-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-macd-rsi-stoch-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._rsi_hist.clear()
        self._stoch_k_hist.clear()
        self._norm.reset()
        self._prev_delta = None
        self._prev_rs = None
        self._prev_threshold = None
        self._stop_price = 0.0
        self._exit_pending = False
