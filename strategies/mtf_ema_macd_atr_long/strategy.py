from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "mtf-ema-macd-atr-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _dema_step(ema1: ExponentialMovingAverage, ema2: ExponentialMovingAverage, value: float) -> float | None:
    ema1.update_raw(value)
    if not ema1.initialized:
        return None
    ema2.update_raw(float(ema1.value))
    if not ema2.initialized:
        return None
    return 2.0 * float(ema1.value) - float(ema2.value)


class MtfEmaMacdAtrLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_tf_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    mtf1_ema_length: PositiveInt = 70
    mtf2_ema_length: PositiveInt = 68
    macd_fast: PositiveInt = 13
    macd_slow: PositiveInt = 18
    macd_signal: PositiveInt = 24
    macd_cross_limit: PositiveFloat = 180.0
    stoch_k_period: PositiveInt = 10
    stoch_smooth: PositiveInt = 3
    stoch_d_period: PositiveInt = 1
    stoch_limit: PositiveFloat = 30.0
    stop_lookback: PositiveInt = 18
    stop_atr_length: PositiveInt = 9
    stop_atr_mult: PositiveFloat = 4.3
    tp_lookback: PositiveInt = 12
    tp_atr_length: PositiveInt = 24
    tp_atr_mult: PositiveFloat = 5.5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEmaMacdAtrLong(Strategy):
    """MTF EMA trend filter with custom MACD crossunder entry and ATR bracket (long only).

    FMZ index 3273 (基于多时框架移动平均线和MACD-的长空开仓策略Long-and-Short-Opening-Strategy-Based-on-Multi-Timeframe-Moving-Average-and-MACD.md).
    Pine long-only: uptrend (close > 1h EMA70 and 1h EMA < 15m EMA68 on hl2), stochastic D < 30,
    MACD crossunder signal with both lines below limit. Entry bracket: lowest(18) - ATR(9)*4.3 stop,
    highest(12) + ATR(24)*5.5 limit.     Chart ``period: 1h`` with native 15m feed for MTF2. Percent TP/SL and optional MTF
    cross exits from Pine defaults are omitted; primary ``strategy.exit`` ATR bracket is kept.

    Changelog 2026-08-14: MACD cross prev values advance on historical bars so warmup does
    not suppress the first post-warmup crossunder entry.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    The ATR bracket fixed at entry exits through a persistent reduce-only latch; a long
    without bracket state (restart: the entry ATR/structure is unknown), without a strategy
    position record, or an unexpected short is closed through the same latch.
    """

    def __init__(self, config: MtfEmaMacdAtrLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_bar_type = _derive_bar_type(config.instrument_id, config.fast_tf_bar_spec)
        self._mtf1 = ExponentialMovingAverage(int(config.mtf1_ema_length))
        self._mtf2 = ExponentialMovingAverage(int(config.mtf2_ema_length))
        self._macd_fast1 = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_fast2 = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow1 = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_slow2 = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_sig1 = ExponentialMovingAverage(int(config.macd_signal))
        self._macd_sig2 = ExponentialMovingAverage(int(config.macd_signal))
        self._stop_atr = AverageTrueRange(int(config.stop_atr_length))
        self._tp_atr = AverageTrueRange(int(config.tp_atr_length))
        lookback = max(int(config.stop_lookback), int(config.tp_lookback), int(config.stoch_k_period) + 5)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._k_raw: deque[float] = deque(maxlen=int(config.stoch_smooth))
        self._mtf2_val: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.fast_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.fast_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.fast_bar_type:
            self._advance_fast(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.fast_bar_type:
            self._advance_fast(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        # Long-only: an unexpected short, a long without a strategy position record or
        # without bracket state (restart) is closed rather than held unprotected.
        risk_hit = is_short or (is_long and (
            not self._has_position_record()
            or self._stop_price <= 0.0
            or self._bracket_hit(high, low)
        ))

        long_sig = self._advance_signal(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        if self._has_pending() or not long_sig or is_long:
            return

        stop = self._long_stop(low)
        tp = self._long_tp(high)
        if stop is None or tp is None:
            return
        self._stop_price = stop
        self._take_profit_price = tp
        if not self._enter(OrderSide.BUY, close):
            self._stop_price = self._take_profit_price = 0.0

    def _advance_fast(self, bar: Bar) -> None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._mtf2.update_raw(hl2)
        if self._mtf2.initialized:
            self._mtf2_val = float(self._mtf2.value)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> bool:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        period = int(self.config.stoch_k_period)
        if len(self._highs) >= period:
            highs = list(self._highs)[-period:]
            lows = list(self._lows)[-period:]
            hi, lo = max(highs), min(lows)
            if hi != lo:
                raw = 100.0 * (close - lo) / (hi - lo)
                self._k_raw.append(raw)
        self._mtf1.update_raw(hl2)
        self._stop_atr.update_raw(high, low, close)
        self._tp_atr.update_raw(high, low, close)

        fast_ma = _dema_step(self._macd_fast1, self._macd_fast2, close)
        slow_ma = _dema_step(self._macd_slow1, self._macd_slow2, close)
        macd = signal = None
        if fast_ma is not None and slow_ma is not None:
            macd = fast_ma - slow_ma
            self._macd_sig1.update_raw(macd)
            if self._macd_sig1.initialized:
                self._macd_sig2.update_raw(float(self._macd_sig1.value))
            if self._macd_sig2.initialized:
                signal = 2.0 * float(self._macd_sig1.value) - float(self._macd_sig2.value)

        long_sig = False
        if macd is not None and signal is not None:
            if trade and self._mtf1.initialized and self._mtf2_val is not None:
                mtf1 = float(self._mtf1.value)
                uptrend = close > mtf1 and mtf1 < self._mtf2_val
                d_val = self._stoch_d()
                stoch_ok = d_val is not None and d_val < float(self.config.stoch_limit)
                prev_macd = self._prev_macd
                prev_signal = self._prev_signal
                cross_dn = (
                    prev_macd is not None
                    and prev_signal is not None
                    and prev_macd >= prev_signal
                    and macd < signal
                )
                limit = float(self.config.macd_cross_limit)
                long_sig = uptrend and stoch_ok and cross_dn and signal < limit and macd < limit
            self._prev_macd = macd
            self._prev_signal = signal
        return long_sig

    def _stoch_d(self) -> float | None:
        if not self._k_raw:
            return None
        k = sum(self._k_raw) / len(self._k_raw)
        return k

    def _long_stop(self, low: float) -> float | None:
        if not self._stop_atr.initialized or not self._lows:
            return None
        lookback = int(self.config.stop_lookback)
        ref = min(list(self._lows)[-lookback:])
        atr = float(self._stop_atr.value)
        return ref - atr * float(self.config.stop_atr_mult)

    def _long_tp(self, high: float) -> float | None:
        if not self._tp_atr.initialized or not self._highs:
            return None
        lookback = int(self.config.tp_lookback)
        ref = max(list(self._highs)[-lookback:])
        atr = float(self._tp_atr.value)
        return ref + atr * float(self.config.tp_atr_mult)

    def _bracket_hit(self, high: float, low: float) -> bool:
        stop_hit = self._stop_price > 0.0 and low <= self._stop_price
        tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
        return stop_hit or tp_hit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _has_position_record(self) -> bool:
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._stop_price = self._take_profit_price = 0.0
        return False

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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.fast_bar_type)

    def on_reset(self) -> None:
        self._mtf1.reset()
        self._mtf2.reset()
        self._macd_fast1.reset()
        self._macd_fast2.reset()
        self._macd_slow1.reset()
        self._macd_slow2.reset()
        self._macd_sig1.reset()
        self._macd_sig2.reset()
        self._stop_atr.reset()
        self._tp_atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._k_raw.clear()
        self._mtf2_val = None
        self._prev_macd = None
        self._prev_signal = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
