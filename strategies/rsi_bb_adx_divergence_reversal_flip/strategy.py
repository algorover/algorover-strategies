from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-bb-adx-divergence-reversal-flip"


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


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


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value


class _DmiAdx:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self.di_plus = 0.0
        self.di_minus = 0.0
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
        self.di_plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        self.di_minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = self.di_plus + self.di_minus
        dx = 0.0 if denom == 0.0 else abs(self.di_plus - self.di_minus) / denom * 100.0
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class RsiBbAdxDivergenceReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 8
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    divergence_lookback: PositiveInt = 5
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    atr_length: PositiveInt = 14
    volume_ma_length: PositiveInt = 20
    trail_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiBbAdxDivergenceReversalFlip(Strategy):
    """RSI divergence reversal entries with BB, ADX, volume, ATR stop and trail.

    FMZ index 3967 (Multi-Indicator-Reversal-Point-Capture-Trading-Strategy.md).
    Bullish divergence plus close above lower BB, volume above SMA, ADX>20; short
    mirrored. ATR initial stop and percent trail from Pine defaults (optional
    exit toggles left false). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending (the port closed and opened in the
    same bar); the ATR stop and trail are fixed only when the entry is submitted. ATR stop
    and trail hits latch reduce-only closes until flat with nothing pending, with no same-
    bar re-entry. A position without a strategy position record or recorded ATR stop (for
    example after a restart, when the entry ATR is unknown) is closed through the latch.
    """

    def __init__(self, config: RsiBbAdxDivergenceReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.divergence_lookback)
        self._closes: deque[float] = deque(maxlen=lb + 1)
        self._rsi_window: deque[float] = deque(maxlen=lb + 1)
        self._lowest_close_hist: deque[float] = deque(maxlen=2)
        self._highest_close_hist: deque[float] = deque(maxlen=2)
        self._lowest_rsi_hist: deque[float] = deque(maxlen=2)
        self._highest_rsi_hist: deque[float] = deque(maxlen=2)
        self._bb_closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._dmi = _DmiAdx(int(config.adx_length))
        self._stop_price = 0.0
        self._trail_stop = 0.0
        self._trail_high = 0.0
        self._trail_low = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = (
            in_position
            and not self._exit_pending
            and self._risk_exit_hit(high, low, close, is_long=is_long)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        bull_sig, bear_sig = signals
        atr_val = self._atr.value
        if atr_val is None:
            return
        if bull_sig and not is_long:
            entry = (OrderSide.BUY, close, low - atr_val, high)
            if is_short:
                self._flip(entry)
            else:
                self._open(*entry)
        elif bear_sig and not is_short:
            entry = (OrderSide.SELL, close, high + atr_val, low)
            if is_long:
                self._flip(entry)
            else:
                self._open(*entry)

    def _bb_bands(self) -> tuple[float, float, float] | None:
        if len(self._bb_closes) < self._bb_closes.maxlen:
            return None
        values = list(self._bb_closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        if deviation <= 1e-5:
            deviation = 1e-5
        std = float(self.config.bb_std_dev)
        return basis - std * deviation, basis, basis + std * deviation

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._rsi.update(close)
        self._bb_closes.append(close)
        self._volumes.append(volume)
        self._atr.update(high, low, close)
        self._dmi.update(high, low, close)
        lb = int(self.config.divergence_lookback)
        if len(self._closes) >= lb:
            window_close = list(self._closes)[-lb:]
            self._lowest_close_hist.append(min(window_close))
            self._highest_close_hist.append(max(window_close))
        if self._rsi.initialized and len(self._rsi_window) >= lb - 1:
            self._rsi_window.append(self._rsi.value)
            if len(self._rsi_window) >= lb:
                window_rsi = list(self._rsi_window)[-lb:]
                self._lowest_rsi_hist.append(min(window_rsi))
                self._highest_rsi_hist.append(max(window_rsi))
        elif self._rsi.initialized:
            self._rsi_window.append(self._rsi.value)
        if not (
            trade
            and self._rsi.initialized
            and self._dmi.initialized
            and len(self._lowest_close_hist) >= 2
            and len(self._lowest_rsi_hist) >= 2
            and len(self._highest_close_hist) >= 2
            and len(self._highest_rsi_hist) >= 2
        ):
            return None
        bands = self._bb_bands()
        if bands is None or len(self._volumes) < self._volumes.maxlen:
            return None
        lower, _, upper = bands
        vol_sma = sum(self._volumes) / len(self._volumes)
        bullish_div = (
            self._lowest_close_hist[-1] < self._lowest_close_hist[-2]
            and self._rsi.value > self._lowest_rsi_hist[-2]
        )
        bearish_div = (
            self._highest_close_hist[-1] > self._highest_close_hist[-2]
            and self._rsi.value < self._highest_rsi_hist[-2]
        )
        bullish_bb = close > lower
        bearish_bb = close < upper
        volume_ok = volume > vol_sma
        adx_ok = self._dmi.adx > float(self.config.adx_threshold)
        bull_sig = bullish_div and bullish_bb and volume_ok and adx_ok
        bear_sig = bearish_div and bearish_bb and volume_ok and adx_ok
        return bull_sig, bear_sig

    def _manage_exit(self, is_long: bool, high: float, low: float, close: float) -> bool:
        trail = float(self.config.trail_pct) / 100.0
        if is_long:
            if self._stop_price > 0.0 and low <= self._stop_price:
                return True
            self._trail_high = max(self._trail_high, high)
            trail_stop = self._trail_high - close * trail
            if self._trail_stop > 0.0 and low <= self._trail_stop:
                return True
            self._trail_stop = trail_stop
        else:
            if self._stop_price > 0.0 and high >= self._stop_price:
                return True
            self._trail_low = min(self._trail_low, low) if self._trail_low > 0.0 else low
            trail_stop = self._trail_low + close * trail
            if self._trail_stop > 0.0 and high >= self._trail_stop:
                return True
            self._trail_stop = trail_stop
        return False

    def _clear_stops(self) -> None:
        self._stop_price = 0.0
        self._trail_stop = 0.0
        self._trail_high = 0.0
        self._trail_low = 0.0

    def _risk_exit_hit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0:
            # Restart or unrecorded position: the entry ATR stop is unknown, so close.
            return True
        return self._manage_exit(is_long, high, low, close)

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

    def _open(self, side: OrderSide, price: float, stop: float, anchor: float) -> None:
        if not self._enter(side, price):
            return
        self._stop_price = stop
        self._trail_stop = 0.0
        if side == OrderSide.BUY:
            self._trail_high = anchor
        else:
            self._trail_low = anchor

    def _flip(self, entry: tuple[OrderSide, float, float, float]) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = entry
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_stops()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi_window.clear()
        self._lowest_close_hist.clear()
        self._highest_close_hist.clear()
        self._lowest_rsi_hist.clear()
        self._highest_rsi_hist.clear()
        self._bb_closes.clear()
        self._volumes.clear()
        self._clear_stops()
        self._exit_pending = False
        self._deferred_entry = None
