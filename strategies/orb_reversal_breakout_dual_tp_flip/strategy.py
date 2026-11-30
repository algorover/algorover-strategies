from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "orb-reversal-breakout-dual-tp-flip"


class OrbReversalBreakoutDualTpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 20
    sma_mid_length: PositiveInt = 50
    sma_trend_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 0.5
    stop_lookback: PositiveInt = 7
    rr_target_1: PositiveFloat = 0.5
    rr_target_2: PositiveFloat = 1.1
    target_1_pct: PositiveFloat = 25.0
    orb_bars: PositiveInt = 15
    volume_threshold_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OrbReversalBreakoutDualTpFlip(Strategy):
    """Reversal, EMA breakout, and ORB entries with dual TP and breakeven stop.

    FMZ index 3946 (Multi-Indicator-Breakout-and-Reversal-Trading-Strategy-A-Dual-Entry-System-with-Opening-Range-Optimization.md).
    Combined long/short from SMA50 reversal, EMA9/20 breakout, and opening-range volume
    breakout. ATR-based stop with two R-multiple targets; stop moves to breakeven after
    first partial fill. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-18: ORB range uses orb_bars window; TP1 reduce fires once.

    Topology: one position at a time (entries only while flat), one reduce-only TP1
    partial close from the actual position quantity. Opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot. The
    entry-time ATR stop (moved to breakeven after TP1) is the loss exit; full exits latch
    (cancel open orders, keep closing reduce-only) until actually flat with nothing
    pending. An open position without level state (for example after a restart) is
    closed through the same latch rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    protection.
    """

    def __init__(self, config: OrbReversalBreakoutDualTpFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be at least 0.1")
        if config.target_1_pct > 100.0:
            raise ValueError("target_1_pct must be at most 100")
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._sma_mid = SimpleMovingAverage(int(config.sma_mid_length))
        self._sma_trend = SimpleMovingAverage(int(config.sma_trend_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._orb_highs: deque[float] = deque(maxlen=int(config.orb_bars))
        self._orb_lows: deque[float] = deque(maxlen=int(config.orb_bars))
        self._orb_vols: deque[float] = deque(maxlen=int(config.orb_bars))
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._bar_idx = 0
        self._orb_high: float | None = None
        self._orb_low: float | None = None
        self._orb_avg_vol: float | None = None
        self._vol_stop = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._qty_total = 0.0
        self._breakeven = False
        self._tp1_hit = False
        self._prev_close: float | None = None
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._prev_sma_mid: float | None = None
        self._prev_orb_high: float | None = None
        self._prev_orb_low: float | None = None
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
        self._bar_idx += 1
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        exit_now = False
        if (is_long or is_short) and not self._exit_pending:
            exit_now = self._manage_position(
                high=high, low=low, close=close, is_long=is_long, is_short=is_short,
            )

        signals = self._advance(bar, trade=True, volume=volume)
        if self._exit_pending or exit_now:
            self._reset_levels()
            in_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        else:
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)

        if signals is None or self._has_pending():
            return
        if is_long or is_short:
            return
        long_sig, short_sig = signals
        if long_sig:
            self._open_position(OrderSide.BUY, close, high, low)
        elif short_sig:
            self._open_position(OrderSide.SELL, close, high, low)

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
        return False

    def _open_position(self, side: OrderSide, close: float, high: float, low: float) -> None:
        if side == OrderSide.BUY:
            stop = min(self._lows) - float(self._atr.value) * float(self.config.stop_atr_mult)
            risk = close - stop
            self._tp1 = close + risk * float(self.config.rr_target_1)
            self._tp2 = close + risk * float(self.config.rr_target_2)
        else:
            stop = max(self._highs) + float(self._atr.value) * float(self.config.stop_atr_mult)
            risk = stop - close
            self._tp1 = close - risk * float(self.config.rr_target_1)
            self._tp2 = close - risk * float(self.config.rr_target_2)
        self._vol_stop = stop
        self._breakeven = False
        self._tp1_hit = False
        qty = self._qty(close)
        if qty is None:
            return
        self._qty_total = qty.as_double()
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _manage_position(
        self,
        *,
        high: float,
        low: float,
        close: float,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        """Apply TP1/breakeven management; return True when the position must fully exit."""
        trade_id = self.config.instrument_id
        positions = self.cache.positions_open(
            instrument_id=trade_id,
            strategy_id=self.id,
        )
        if not positions or self._qty_total <= 0.0 or self._vol_stop <= 0.0:
            # Net position without strategy record or level state (e.g. after a restart):
            # exit rather than hold unprotected.
            return True
        pos = positions[0]
        current_qty = abs(float(pos.quantity))
        if not self._breakeven and current_qty < self._qty_total:
            entry = float(pos.avg_px_open)
            self._vol_stop = entry
            self._breakeven = True
        tp1_frac = float(self.config.target_1_pct) / 100.0
        if is_long:
            if (
                not self._tp1_hit
                and high >= self._tp1
                and current_qty >= self._qty_total * (1.0 - tp1_frac * 0.5)
            ):
                self._tp1_hit = True
                self._reduce(current_qty * tp1_frac, OrderSide.SELL)
            return high >= self._tp2 or low <= self._vol_stop
        if is_short:
            if (
                not self._tp1_hit
                and low <= self._tp1
                and current_qty >= self._qty_total * (1.0 - tp1_frac * 0.5)
            ):
                self._tp1_hit = True
                self._reduce(current_qty * tp1_frac, OrderSide.BUY)
            return low <= self._tp2 or high >= self._vol_stop
        return False

    def _reduce(self, qty: float, side: OrderSide) -> None:
        if qty <= 0.0:
            return
        try:
            reduce_qty = self.instrument.make_qty(qty, round_down=True)
        except (ValueError, AttributeError):
            return
        if reduce_qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=reduce_qty,
                reduce_only=True,
            ),
        )

    def _advance(self, bar: Bar, *, trade: bool, volume: float = 0.0) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_ema_fast
        prev_slow = self._prev_ema_slow
        prev_mid = self._prev_sma_mid
        prev_orb_high = self._prev_orb_high
        prev_orb_low = self._prev_orb_low

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._sma_mid.update_raw(close)
        self._sma_trend.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)
        self._lows.append(low)
        self._highs.append(high)
        if volume > 0.0:
            self._cum_pv += close * volume
            self._cum_vol += volume
        vwap = self._cum_pv / self._cum_vol if self._cum_vol > 0.0 else close

        orb_bars = int(self.config.orb_bars)
        self._orb_highs.append(high)
        self._orb_lows.append(low)
        self._orb_vols.append(volume)
        if self._bar_idx == orb_bars:
            self._orb_high = max(self._orb_highs)
            self._orb_low = min(self._orb_lows)
            vol_list = list(self._orb_vols)
            self._orb_avg_vol = sum(vol_list) / len(vol_list) if vol_list else 1.0
        elif self._bar_idx < orb_bars:
            self._orb_high = None
            self._orb_low = None

        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._sma_mid.initialized
            and self._sma_trend.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and len(self._lows) == self._lows.maxlen
        ):
            self._prev_close = close
            self._prev_ema_fast = float(self._ema_fast.value) if self._ema_fast.initialized else None
            self._prev_ema_slow = float(self._ema_slow.value) if self._ema_slow.initialized else None
            self._prev_sma_mid = float(self._sma_mid.value) if self._sma_mid.initialized else None
            self._prev_orb_high = self._orb_high
            self._prev_orb_low = self._orb_low
            return None

        fast = float(self._ema_fast.value)
        slow = float(self._ema_slow.value)
        sma_mid = float(self._sma_mid.value)
        sma_trend = float(self._sma_trend.value)
        rsi = float(self._rsi.value) * 100.0
        trend_up = close > sma_trend
        trend_down = close < sma_trend
        vol_mult = float(self.config.volume_threshold_mult)
        orb_long = (
            self._orb_high is not None
            and prev_orb_high is not None
            and prev_close is not None
            and prev_close <= prev_orb_high
            and close > self._orb_high
            and volume > (self._orb_avg_vol or 0.0) * vol_mult
        )
        orb_short = (
            self._orb_low is not None
            and prev_orb_low is not None
            and prev_close is not None
            and prev_close >= prev_orb_low
            and close < self._orb_low
            and volume > (self._orb_avg_vol or 0.0) * vol_mult
        )
        reversal_long = (
            prev_close is not None
            and prev_mid is not None
            and _crossed_over(prev_close, prev_mid, close, sma_mid)
            and rsi < float(self.config.rsi_oversold)
            and close < vwap
            and trend_up
        )
        reversal_short = (
            prev_close is not None
            and prev_mid is not None
            and _crossed_under(prev_close, prev_mid, close, sma_mid)
            and rsi > float(self.config.rsi_overbought)
            and close > vwap
            and trend_down
        )
        breakout_long = (
            prev_fast is not None
            and prev_slow is not None
            and _crossed_over(prev_fast, prev_slow, fast, slow)
            and close > vwap
            and trend_up
        )
        breakout_short = (
            prev_fast is not None
            and prev_slow is not None
            and _crossed_under(prev_fast, prev_slow, fast, slow)
            and close < vwap
            and trend_down
        )
        long_sig = reversal_long or breakout_long or orb_long
        short_sig = reversal_short or breakout_short or orb_short

        self._prev_close = close
        self._prev_ema_fast = fast
        self._prev_ema_slow = slow
        self._prev_sma_mid = sma_mid
        self._prev_orb_high = self._orb_high
        self._prev_orb_low = self._orb_low
        if not trade:
            return False, False
        return long_sig, short_sig

    def _reset_levels(self) -> None:
        self._vol_stop = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._qty_total = 0.0
        self._breakeven = False
        self._tp1_hit = False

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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._sma_mid.reset()
        self._sma_trend.reset()
        self._rsi.reset()
        self._atr.reset()
        self._lows.clear()
        self._highs.clear()
        self._orb_highs.clear()
        self._orb_lows.clear()
        self._orb_vols.clear()
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._bar_idx = 0
        self._orb_high = None
        self._orb_low = None
        self._orb_avg_vol = None
        self._prev_close = None
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._prev_sma_mid = None
        self._prev_orb_high = None
        self._prev_orb_low = None
        self._reset_levels()
