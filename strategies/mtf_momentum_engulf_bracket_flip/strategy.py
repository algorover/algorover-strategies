from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-momentum-engulf-bracket-flip"
MIN_SL_MULT = 0.1


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _TrendTracker:
    def __init__(self, fast_len: int, slow_len: int, rsi_len: int) -> None:
        self._fast = ExponentialMovingAverage(fast_len)
        self._slow = ExponentialMovingAverage(slow_len)
        self._rsi = RelativeStrengthIndex(rsi_len, ma_type=MovingAverageType.WILDER)
        self.trend = 0

    @property
    def ready(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._rsi.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update_raw(close)
        if not self.ready:
            return
        fast_val = float(self._fast.value)
        slow_val = float(self._slow.value)
        # 直接在原生量纲比较，百分制中点 50 对应 0.5。
        rsi_val = float(self._rsi.value)
        if fast_val > slow_val and rsi_val > 0.5 and close > fast_val:
            self.trend = 1
        elif fast_val < slow_val and rsi_val < 0.5 and close < fast_val:
            self.trend = -1
        else:
            self.trend = 0

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._rsi.reset()
        self.trend = 0


class _Vwma:
    def __init__(self, length: int) -> None:
        self._closes: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float, volume: float) -> None:
        self._closes.append(close)
        self._volumes.append(volume)
        if len(self._closes) < self._closes.maxlen:
            return
        vol_sum = sum(self._volumes)
        self.value = sum(c * v for c, v in zip(self._closes, self._volumes)) / vol_sum if vol_sum else close

    def reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        self.value = None


class MtfMomentumEngulfBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tf_1m_spec: str = "1-MINUTE-LAST-EXTERNAL"
    tf_5m_spec: str = "5-MINUTE-LAST-EXTERNAL"
    tf_15m_spec: str = "15-MINUTE-LAST-EXTERNAL"
    tf_1h_spec: str = "1-HOUR-LAST-EXTERNAL"
    tf_4h_spec: str = "4-HOUR-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    volume_ma_length: PositiveInt = 20
    volume_spike_multiple: PositiveFloat = 2.0
    rsi_long_threshold: PositiveFloat = 55.0
    rsi_short_threshold: PositiveFloat = 45.0
    cmi_period: PositiveInt = 14
    cmi_threshold: PositiveFloat = 30.0
    vwma_length: PositiveInt = 20
    tp_multiplier: PositiveFloat = 2.0
    sl_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfMomentumEngulfBracketFlip(Strategy):
    """Five-TF EMA/RSI confluence with engulfing, volume, CMI, and bracket flips.

    FMZ index 4081 (多时间框架融合型动量捕捉自动交易策略-Multi-Timeframe-Momentum-Confluence-Automated-Trading-Strategy.md).
    Pine requires all five ``request.security`` trends aligned plus engulfing, volume spike,
    RSI/CMI/VWMA filters; ``strategy.exit`` brackets from bar range × multipliers.
    Chart ``period: 1h`` with native 1m/5m/15m/1h/4h feeds.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    signal-bar bracket is armed only for an approved entry; bracket exits latch:
    cancel open orders and keep closing reduce-only until actually flat. A position
    without bracket state (e.g. after a restart) is closed through the latch because
    the signal-bar range cannot be recovered. Historical and live signal bars warm
    the entry RSI, volume average, VWMA, and CMI state without submitting orders
    on the historical path. The chart bar is also the 1h trend feed, so a live
    signal bar updates that timeframe trend before the entry decision.
    Pine thresholds remain on the 0-100 scale in the config and are divided by
    100 for strict comparisons with native 0-1 RSI; the trend midpoint is 0.5.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, bracket latch and restart protection.
    Changelog 2026-11-02: historical signal bars warm the same entry state as live bars.
    Changelog 2026-11-03: live signal bars update the matching timeframe trend.
    """

    def __init__(self, config: MtfMomentumEngulfBracketFlipConfig) -> None:
        super().__init__(config)
        # 配置与界面阈值使用百分制，同时拒绝 NaN 和无穷值；比较时再缩回原生量纲。
        for name in ("rsi_long_threshold", "rsi_short_threshold"):
            if not 0.0 < getattr(config, name) <= 100.0:
                raise ValueError(f"{name} must be in (0, 100]")
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if float(config.sl_multiplier) < MIN_SL_MULT:
            raise ValueError(f"sl_multiplier must be >= {MIN_SL_MULT}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._planned_bracket: tuple[float, float] = (0.0, 0.0)
        fast = int(config.fast_ema_length)
        slow = int(config.slow_ema_length)
        rsi_len = int(config.rsi_length)
        self._tf_specs = {
            "1m": config.tf_1m_spec,
            "5m": config.tf_5m_spec,
            "15m": config.tf_15m_spec,
            "1h": config.tf_1h_spec,
            "4h": config.tf_4h_spec,
        }
        self._tf_bar_types = {
            key: _derive_bar_type(config.instrument_id, spec)
            for key, spec in self._tf_specs.items()
        }
        self._trends = {key: _TrendTracker(fast, slow, rsi_len) for key in self._tf_specs}
        self._rsi = RelativeStrengthIndex(rsi_len, ma_type=MovingAverageType.WILDER)
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._vwma = _Vwma(int(config.vwma_length))
        self._highs: deque[float] = deque(maxlen=int(config.cmi_period) + 1)
        self._lows: deque[float] = deque(maxlen=int(config.cmi_period) + 1)
        self._closes: deque[float] = deque(maxlen=int(config.cmi_period) + 1)
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        seen: set[BarType] = set()
        for bar_type in self._tf_bar_types.values():
            if bar_type not in seen:
                self.request_bars(bar_type, start=start)
                self.subscribe_bars(bar_type)
                seen.add(bar_type)
        if self.signal_bar_type not in seen:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        self._route_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type != self.signal_bar_type:
            self._route_bar(bar, trade=False)
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        # The 1h chart bar is also the 1h trend feed. Route it before the entry
        # decision so the fast EMA updates, matching historical warmup.
        signals = self._route_bar(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._clear_bracket()
        exit_hit = in_position and not self._exit_pending and self._stop_hit(close, is_long)
        if self._exit_pending or exit_hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        if signals["long"] and not is_long:
            self._planned_bracket = self._plan_bracket(close, high, low, long=True)
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signals["short"] and not is_short:
            self._planned_bracket = self._plan_bracket(close, high, low, long=False)
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stop_hit(self, close: float, is_long: bool) -> bool:
        """Close-based bar-range bracket; without bracket state the position is closed."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # The source distance comes from the signal bar range, which is not recoverable
            # after a restart: exit rather than hold unprotected.
            return True
        if is_long:
            return close <= self._stop_price or close >= self._take_profit_price
        return close >= self._stop_price or close <= self._take_profit_price

    def _update_timeframe_trend(self, bar: Bar) -> None:
        for key, bar_type in self._tf_bar_types.items():
            if bar.bar_type == bar_type:
                self._trends[key].update(bar.close.as_double())
                return

    def _route_bar(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        self._update_timeframe_trend(bar)
        if bar.bar_type == self.signal_bar_type:
            return self._advance_signal(bar, trade=trade)
        return None

    def _all_trends_ready(self) -> bool:
        return all(tracker.ready for tracker in self._trends.values())

    def _cmi(self) -> float | None:
        period = int(self.config.cmi_period)
        if len(self._closes) <= period:
            return None
        closes = list(self._closes)
        highs = list(self._highs)
        lows = list(self._lows)
        hi = max(highs[-period:])
        lo = min(lows[-period:])
        if hi == lo:
            return 0.0
        return 100.0 * abs(closes[-1] - closes[-1 - period]) / (hi - lo)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        self._rsi.update_raw(close)
        self._volume_ma.update_raw(volume)
        self._vwma.update(close, volume)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        if not self._all_trends_ready() or not self._rsi.initialized or not self._volume_ma.initialized:
            self._prev_open, self._prev_close = open_, close
            return None
        if not self._vwma.initialized:
            self._prev_open, self._prev_close = open_, close
            return None

        cmi = self._cmi()
        if cmi is None:
            self._prev_open, self._prev_close = open_, close
            return None

        all_buy = all(t.trend == 1 for t in self._trends.values())
        all_sell = all(t.trend == -1 for t in self._trends.values())
        vol_spike = volume > float(self._volume_ma.value) * float(self.config.volume_spike_multiple)
        bullish_engulf = False
        bearish_engulf = False
        if self._prev_open is not None and self._prev_close is not None:
            bullish_engulf = (
                self._prev_open > self._prev_close
                and close > open_
                and open_ < self._prev_close
                and close > self._prev_open
            )
            bearish_engulf = (
                self._prev_open < self._prev_close
                and close < open_
                and open_ > self._prev_close
                and close < self._prev_open
            )

        # 只转换阈值，保留原生 RSI，避免百分制乘法使恰等于 55 的信号误开仓。
        rsi_val = float(self._rsi.value)
        vwma_val = float(self._vwma.value)
        long_entry = (
            all_buy
            and bullish_engulf
            and vol_spike
            and rsi_val > float(self.config.rsi_long_threshold) / 100.0
            and cmi > float(self.config.cmi_threshold)
            and close > vwma_val
        )
        short_entry = (
            all_sell
            and bearish_engulf
            and vol_spike
            and rsi_val < float(self.config.rsi_short_threshold) / 100.0
            and cmi > float(self.config.cmi_threshold)
            and close < vwma_val
        )

        self._prev_open, self._prev_close = open_, close
        if not trade:
            return None
        return {"long": long_entry, "short": short_entry}

    def _plan_bracket(
        self, entry: float, high: float, low: float, *, long: bool,
    ) -> tuple[float, float]:
        """Return ``(stop, take_profit)`` from the signal bar range and multipliers."""
        span = high - low
        sl_mult = float(self.config.sl_multiplier)
        tp_mult = float(self.config.tp_multiplier)
        if long:
            stop = entry - span * sl_mult
            return stop, entry + (entry - stop) * tp_mult
        stop = entry + span * sl_mult
        return stop, entry - (stop - entry) * tp_mult

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._stop_price, self._take_profit_price = self._planned_bracket

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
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
        for bar_type in {self.signal_bar_type, *self._tf_bar_types.values()}:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        for tracker in self._trends.values():
            tracker.reset()
        self._rsi.reset()
        self._volume_ma.reset()
        self._vwma.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._prev_open = None
        self._prev_close = None
        self._clear_bracket()
