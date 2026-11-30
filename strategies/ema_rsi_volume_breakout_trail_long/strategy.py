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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


STRATEGY_SLUG = "ema-rsi-volume-breakout-trail-long"


class EmaRsiVolumeBreakoutTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 20
    rsi_length: PositiveInt = 14
    volume_avg_length: PositiveInt = 20
    volume_mult: PositiveFloat = 1.5
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 0.5
    trail_atr_mult: PositiveFloat = 2.0
    divergence_lookback: PositiveInt = 5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiVolumeBreakoutTrailLong(Strategy):
    """EMA trend breakout long with volume confirm and ATR stop/trail.

    FMZ index 3968 (Multi-Indicator-Momentum-Breakout-Quantitative-Trading-Strategy.md).
    Long when close breaks prior high above fast EMA, volume > 1.5×SMA(20), and close
    above slow EMA for two bars (prev close vs current slow EMA per Pine).
    RSI>50 filter computed but not in Pine entry gate.
    Stop at prior low minus 0.5×ATR; trail 2×ATR while close above fast EMA.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Long only.
    2026-08-18: trend confirm uses prev close vs current slow EMA; stop uses prior bar low.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, and only while flat with no pending orders. The ATR stop
    fixed at entry (prior low minus ``stop_atr_mult`` x ATR) is the loss exit; a stop or
    trail breach, or a position without a known stop (restart/external, including any
    short), closes reduce-only and latches (cancel open orders, keep closing) until actually
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch.
    """

    def __init__(self, config: EmaRsiVolumeBreakoutTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_avg_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._rsi_lows: deque[float] = deque(maxlen=int(config.divergence_lookback) * 2)
        self._lows: deque[float] = deque(maxlen=int(config.divergence_lookback) * 2)
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._prev_close = 0.0
        self._prev_fast_ema = 0.0
        self._has_prev = False
        self._stop_price = 0.0
        self._trail_stop = 0.0
        self._trail_high = 0.0
        self._trail_active = False
        self._entry_ref_low = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed like a position without a known stop.
        exit_hit = is_short or (is_long and self._manage_exit(high, low, close))
        entry_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if not entry_sig or in_position or self._has_pending():
            return
        atr_val = self._atr.value
        if atr_val is None:
            return
        self._stop_price = self._entry_ref_low - atr_val * float(self.config.stop_atr_mult)
        self._trail_high = high
        self._trail_stop = 0.0
        self._trail_active = close > float(self._ema_fast.value)
        if not self._enter(OrderSide.BUY, close):
            self._clear_stops()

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
        self._clear_stops()
        return False

    def _bearish_divergence(self) -> bool:
        lb = int(self.config.divergence_lookback)
        if len(self._rsi_lows) < lb * 2 or len(self._lows) < lb * 2:
            return False
        rsi_vals = list(self._rsi_lows)
        low_vals = list(self._lows)
        rsi_low_current = min(rsi_vals[-lb:])
        rsi_low_previous = min(rsi_vals[-lb * 2 : -lb])
        low_low_previous = min(low_vals[-lb * 2 : -lb])
        current_low = low_vals[-1]
        return rsi_low_current > rsi_low_previous and current_low < low_low_previous

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        entry_ref_low = self._prev_low if self._has_prev else low
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._volumes.append(volume)
        self._atr.update(high, low, close)
        if self._rsi.initialized:
            self._rsi_lows.append(float(self._rsi.value))
            self._lows.append(low)
        entry = False
        if (
            trade
            and self._has_prev
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and len(self._volumes) == self._volumes.maxlen
            and self._atr.value is not None
        ):
            fast = float(self._ema_fast.value)
            slow = float(self._ema_slow.value)
            vol_avg = sum(self._volumes) / len(self._volumes)
            valid_breakout = close > self._prev_high and close > fast
            volume_ok = volume > vol_avg * float(self.config.volume_mult)
            trend_ok = close > slow and self._prev_close > slow
            entry = valid_breakout and volume_ok and trend_ok
            if entry:
                self._entry_ref_low = entry_ref_low
        self._prev_high = high
        self._prev_low = low
        if self._ema_fast.initialized:
            self._prev_fast_ema = float(self._ema_fast.value)
        self._prev_close = close
        self._has_prev = True
        return entry

    def _manage_exit(self, high: float, low: float, close: float) -> bool:
        """Return True when the long must be closed; the caller closes through the latch."""
        if self._stop_price <= 0.0:
            # Position without a known stop (restart/external): exit rather than hold.
            return True
        if low <= self._stop_price:
            return True
        fast = float(self._ema_fast.value) if self._ema_fast.initialized else close
        if close > fast:
            self._trail_active = True
        if not self._trail_active:
            return False
        atr_val = self._atr.value
        if atr_val is None:
            return False
        self._trail_high = max(self._trail_high, high)
        offset = atr_val * float(self.config.trail_atr_mult)
        trail_stop = self._trail_high - offset
        if self._trail_stop > 0.0 and low <= self._trail_stop:
            return True
        self._trail_stop = trail_stop
        return False

    def _clear_stops(self) -> None:
        self._stop_price = 0.0
        self._trail_stop = 0.0
        self._trail_high = 0.0
        self._trail_active = False

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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

    def on_reset(self) -> None:
        self._volumes.clear()
        self._rsi_lows.clear()
        self._lows.clear()
        self._has_prev = False
        self._clear_stops()
        self._exit_pending = False
