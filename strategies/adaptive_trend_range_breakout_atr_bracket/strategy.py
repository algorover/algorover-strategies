from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
    AverageTrueRange,
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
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

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class AdaptiveTrendRangeBreakoutAtrBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    obv_length: PositiveInt = 20
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 35.0
    atr_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    stop_loss_atr_mult: PositiveFloat = 1.2
    risk_reward: PositiveFloat = 3.0
    use_trend_trading: bool = True
    use_range_trading: bool = True
    use_breakout_trading: bool = True
    warmup_days: PositiveInt = 90


class AdaptiveTrendRangeBreakoutAtrBracket(Strategy):
    """Adaptive trend, range and breakout entries with ATR brackets.

    FMZ index 4134 (多策略自适应趋势跟踪与突破交易系统-Multi-Strategy-Adaptive-Trend-Following-and-Breakout-Trading-System.md).
    Pine trend long when close>EMA and ADX>25 with RSI oversold and volume filter; range
    mean-revert long/short in non-trend channel; breakout long on close above prior highest
    with OBV confirmation. Each entry posts ATR stop and 3:1 reward bracket. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Managed capital-fraction sizing replaces Pine percent-of-capital sizing.
    Changelog 2026-08-18: breakout OBV lag uses ``close[obvLength]`` indexing, not bar-to-bar.
    """

    def __init__(self, config: AdaptiveTrendRangeBreakoutAtrBracketConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._volume_sma = SimpleMovingAverage(int(config.obv_length))
        self._plus_dm_rma = _WilderRma(int(config.adx_length))
        self._minus_dm_rma = _WilderRma(int(config.adx_length))
        self._adx_rma = _WilderRma(int(config.adx_length))
        self._closes: deque[float] = deque(maxlen=int(config.obv_length) + 2)
        self._lagged_closes: deque[float] = deque(maxlen=int(config.obv_length) + 2)
        self._obv = 0.0
        self._obv_lagged_cum = 0.0
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._adx = 0.0
        self._adx_ready = False
        self._vol_stop_price = 0.0
        self._take_profit_price = 0.0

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if self._bracket_hit(high=high, low=low, is_long=is_long):
                self._close_all()
                is_long = is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            if is_short:
                self._close_all()
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._close_all()
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        prev_high = self._prev_high
        prev_low = self._prev_low

        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._volume_sma.update_raw(volume)

        if prev_high is not None and prev_low is not None and prev_close is not None:
            up_move = high - prev_high
            down_move = prev_low - low
            plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
            minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
            plus_rma = self._plus_dm_rma.update(plus_dm)
            minus_rma = self._minus_dm_rma.update(minus_dm)
            if plus_rma is not None and minus_rma is not None:
                denom = max(plus_rma + minus_rma, 1.0)
                dx = 100.0 * abs(plus_rma - minus_rma) / denom
                adx_r = self._adx_rma.update(dx)
                if adx_r is not None:
                    self._adx = adx_r
                    self._adx_ready = True

        if prev_close is not None:
            self._obv += (close - prev_close) * volume
            obv_len = int(self.config.obv_length)
            if len(self._lagged_closes) >= obv_len + 1:
                lagged_close = self._lagged_closes[obv_len - 1]
                lagged_prev = self._lagged_closes[obv_len]
                self._obv_lagged_cum += (lagged_close - lagged_prev) * volume

        self._closes.append(close)
        self._lagged_closes.appendleft(close)
        self._prev_close = close
        self._prev_high = high
        self._prev_low = low

        if not (
            self._ema.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and self._volume_sma.initialized
            and self._adx_ready
            and len(self._closes) >= int(self.config.obv_length) + 1
        ):
            return None

        rsi_val = float(self._rsi.value)
        atr_val = float(self._atr.value)
        ema_val = float(self._ema.value)
        volume_filter = volume > float(self._volume_sma.value)
        is_trending = close > ema_val and self._adx > float(self.config.adx_threshold)
        is_oversold = rsi_val < float(self.config.rsi_oversold)
        is_overbought = rsi_val > float(self.config.rsi_overbought)
        prior_closes = list(self._closes)[:-1]
        highest_prior = max(prior_closes[-int(self.config.obv_length) :]) if prior_closes else close
        channel_high = max(self._closes)
        channel_low = min(self._closes)
        is_breakout = close > highest_prior and self._obv > self._obv_lagged_cum
        is_range = (not is_trending) and close < channel_high and close > channel_low

        long_sig = short_sig = False
        if trade:
            if self.config.use_trend_trading and is_trending and is_oversold and volume_filter:
                long_sig = True
            if self.config.use_range_trading and is_range and is_oversold and volume_filter:
                long_sig = True
            if self.config.use_breakout_trading and is_breakout and volume_filter:
                long_sig = True
            if self.config.use_range_trading and is_range and is_overbought and volume_filter:
                short_sig = True
            if long_sig or short_sig:
                self._set_bracket(entry=close, atr=atr_val, is_long=long_sig or not short_sig)
        return long_sig, short_sig

    def _set_bracket(self, *, entry: float, atr: float, is_long: bool) -> None:
        mult = float(self.config.stop_loss_atr_mult)
        rr = float(self.config.risk_reward)
        if is_long:
            self._vol_stop_price = entry - mult * atr
            self._take_profit_price = entry + rr * mult * atr
        else:
            self._vol_stop_price = entry + mult * atr
            self._take_profit_price = entry - rr * mult * atr

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._vol_stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            if low <= self._vol_stop_price:
                return True
            return high >= self._take_profit_price
        if high >= self._vol_stop_price:
            return True
        return low <= self._take_profit_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _close_all(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._vol_stop_price = 0.0
        self._take_profit_price = 0.0

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=(float(self.config.max_equivalent_leverage)
                                         if self.config.max_equivalent_leverage is not None else None),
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
            emit_order_sizing_rejection(
                strategy_slug="adaptive-trend-range-breakout-atr-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-trend-range-breakout-atr-bracket",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_gross_exposure": decision.current_gross_exposure,
                     "reserved_open_order_exposure": decision.reserved_open_order_exposure,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._rsi.reset()
        self._atr.reset()
        self._volume_sma.reset()
        self._plus_dm_rma.reset()
        self._minus_dm_rma.reset()
        self._adx_rma.reset()
        self._closes.clear()
        self._lagged_closes.clear()
        self._obv = 0.0
        self._obv_lagged_cum = 0.0
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None
        self._adx = 0.0
        self._adx_ready = False
        self._vol_stop_price = 0.0
        self._take_profit_price = 0.0
