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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _JurikMovingAverage:
    def __init__(self, period: int, phase: int, power: float) -> None:
        self._phase_ratio = 0.5 if phase < -100 else 2.5 if phase > 100 else phase / 100.0 + 1.5
        self._beta = 0.45 * (period - 1) / (0.45 * (period - 1) + 2.0)
        self._alpha = self._beta**power
        self.reset()

    def update(self, value: float) -> float:
        self._e0 = (1.0 - self._alpha) * value + self._alpha * self._e0
        self._e1 = (value - self._e0) * (1.0 - self._beta) + self._beta * self._e1
        self._e2 = (
            (self._e0 + self._phase_ratio * self._e1 - self._jma) * (1.0 - self._alpha) ** 2
            + self._alpha**2 * self._e2
        )
        self._jma = self._e2 + self._jma
        return self._jma

    def reset(self) -> None:
        self._e0 = 0.0
        self._e1 = 0.0
        self._e2 = 0.0
        self._jma = 0.0


class _PineEma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self._period - 1) + value) / self._period
        return self.value


class _Sma:
    def __init__(self, period: int) -> None:
        self._buf: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._buf.append(value)
        if len(self._buf) < self._buf.maxlen:
            return None
        self.value = sum(self._buf) / len(self._buf)
        return self.value


class _RangeFilter:
    def __init__(self, period: int, mult: float) -> None:
        self._mult = mult
        self._avrng = _PineEma(period)
        self._smoothrng_ema = _PineEma(period * 2 - 1)
        self._filt: float | None = None
        self._upward = 0
        self._downward = 0
        self._prev_src: float | None = None

    def update(self, src: float) -> tuple[float | None, float | None, int, int]:
        if self._prev_src is None:
            self._prev_src = src
            return None, None, 0, 0
        avrng = self._avrng.update(abs(src - self._prev_src))
        self._prev_src = src
        if avrng is None:
            return None, None, 0, 0
        smoothrng_val = self._smoothrng_ema.update(avrng)
        if smoothrng_val is None:
            return None, None, 0, 0
        smoothrng = smoothrng_val * self._mult
        prev_filt = self._filt if self._filt is not None else src
        filt = max(src - smoothrng, prev_filt) if src > prev_filt else min(src + smoothrng, prev_filt)
        if filt > prev_filt:
            self._upward += 1
            self._downward = 0
        elif filt < prev_filt:
            self._downward += 1
            self._upward = 0
        self._filt = filt
        return filt + smoothrng, filt - smoothrng, self._upward, self._downward


class _ClassicAdx:
    def __init__(self, length: int) -> None:
        self._plus = _Rma(length)
        self._minus = _Rma(length)
        self._tr = _Rma(length)
        self._adx = _Rma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self.plus_di: float | None = None
        self.minus_di: float | None = None
        self.adx: float | None = None

    def update(self, high: float, low: float) -> bool:
        if self._prev_high is None or self._prev_low is None:
            self._prev_high, self._prev_low = high, low
            return False
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_high), abs(low - self._prev_low))
        self._prev_high, self._prev_low = high, low
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        tr_r = self._tr.update(tr)
        if plus_r is None or minus_r is None or tr_r is None or tr_r == 0.0:
            return False
        self.plus_di = 100.0 * plus_r / tr_r
        self.minus_di = 100.0 * minus_r / tr_r
        denom = self.plus_di + self.minus_di
        dx = 0.0 if denom == 0.0 else abs(self.plus_di - self.minus_di) / denom * 100.0
        adx = self._adx.update(dx)
        if adx is None:
            return False
        self.adx = adx
        return True


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._highs.append(high)
            self._lows.append(low)
            self._closes.append(close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        return sar


class _WiMa:
    def __init__(self, length: int) -> None:
        self._length = length
        self._value = 0.0
        self._initialized = False

    def update(self, value: float) -> float:
        if not self._initialized:
            self._value = value
            self._initialized = True
            return self._value
        self._value = (value + self._value * (self._length - 1)) / self._length
        return self._value


STRATEGY_SLUG = "super-repanocha-confirm-flip"


class SuperRepanochaConfirmFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    jma_length: PositiveInt = 18
    jma_phase: int = 21
    jma_power: PositiveFloat = 2.0
    rf_period: PositiveInt = 28
    rf_mult: PositiveFloat = 1.6
    adx_length: PositiveInt = 16
    adx_threshold: PositiveFloat = 17.0
    sar_start: PositiveFloat = 0.22
    sar_increment: PositiveFloat = 0.2
    sar_max: PositiveFloat = 0.12
    rsi_length: PositiveInt = 21
    rsi_center: PositiveFloat = 52.0
    macd_fast: PositiveInt = 7
    macd_slow: PositiveInt = 16
    macd_signal: PositiveInt = 10
    volume_sma_length: PositiveInt = 30
    volume_factor: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class SuperRepanochaConfirmFlip(Strategy):
    """SuPeR-RePaNoCHa multi-indicator confirmed flip entries.

    FMZ index 5586 (Quant-Trend-Trading-Strategy.md / SuPeR-RePaNoCHa #2TP#).
    Pine AND-gates JMA trend, range-filter band break, ADX DI, SAR side,
    volume-weighted RSI center, MACD histogram, and volume surge; confirmed
    ``longCondition``/``shortCondition`` flip via ``strategy.entry``. Omitted:
    pyramiding legs, dual TP splits, XL/XS exits, backtest date gate. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared managed
    capital fraction (``initial_capital x leverage x order_fraction``, replacing the
    account-balance ``notional_fraction``) with the Runtime exposure snapshot. A flip
    closes reduce-only first and opens only in ``on_position_closed`` once flat with
    nothing pending. Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it (or a position without an average entry, e.g. after a restart)
    cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: SuperRepanochaConfirmFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._jma = _JurikMovingAverage(
            int(config.jma_length), int(config.jma_phase), float(config.jma_power)
        )
        self._prev_jma: float | None = None
        self._rf = _RangeFilter(int(config.rf_period), float(config.rf_mult))
        self._adx = _ClassicAdx(int(config.adx_length))
        self._sar = _ParabolicSar(
            float(config.sar_start), float(config.sar_increment), float(config.sar_max)
        )
        self._rsi_up = _WiMa(int(config.rsi_length))
        self._rsi_dn = _WiMa(int(config.rsi_length))
        self._prev_src: float | None = None
        self._macd_fast = _PineEma(int(config.macd_fast))
        self._macd_slow = _PineEma(int(config.macd_slow))
        self._macd_signal = _PineEma(int(config.macd_signal))
        self._vol_sma = _Sma(int(config.volume_sma_length))
        self._cond_ini_long = 0
        self._cond_ini_short = 0
        self._prev_long_cond = False
        self._prev_short_cond = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
        if side is None:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        src = (high + low + close) / 3.0

        jma = self._jma.update(src)
        jma_rising = self._prev_jma is not None and jma > self._prev_jma
        jma_falling = self._prev_jma is not None and jma < self._prev_jma
        self._prev_jma = jma

        hband, lband, upward, downward = self._rf.update(src)
        if hband is None or lband is None or not self._adx.update(high, low):
            return None
        plus_di = self._adx.plus_di
        minus_di = self._adx.minus_di
        adx = self._adx.adx
        assert plus_di is not None and minus_di is not None and adx is not None

        sar = self._sar.update(high, low, close)
        if sar is None:
            return None

        if self._prev_src is None:
            self._prev_src = src
            return None
        change = src - self._prev_src
        up_vol = abs(change) * volume if change > 0.0 else 0.0
        dn_vol = abs(change) * volume if change < 0.0 else 0.0
        self._prev_src = src
        upt = self._rsi_up.update(up_vol)
        dnt = self._rsi_dn.update(dn_vol)
        rsi_v = 0.0 if upt + dnt == 0.0 else 100.0 * upt / (upt + dnt)

        fast = self._macd_fast.update(src)
        slow = self._macd_slow.update(src)
        if fast is None or slow is None:
            return None
        macd_line = fast - slow
        signal = self._macd_signal.update(macd_line)
        if signal is None:
            return None
        hist = macd_line - signal

        vol_sma = self._vol_sma.update(volume)
        if vol_sma is None:
            return None

        long_cond = (
            jma_rising
            and high > hband
            and upward > 0
            and plus_di > minus_di
            and adx > float(self.config.adx_threshold)
            and sar < close
            and rsi_v > float(self.config.rsi_center)
            and hist > 0.0
            and volume > vol_sma * float(self.config.volume_factor)
        )
        short_cond = (
            jma_falling
            and low < lband
            and downward > 0
            and plus_di < minus_di
            and adx > float(self.config.adx_threshold)
            and sar > close
            and rsi_v < float(self.config.rsi_center)
            and hist < 0.0
            and volume > vol_sma * float(self.config.volume_factor)
        )

        if not trade:
            self._prev_long_cond = long_cond
            self._prev_short_cond = short_cond
            if long_cond:
                self._cond_ini_long = 1
            elif short_cond:
                self._cond_ini_long = -1
            if long_cond:
                self._cond_ini_short = 1
            elif short_cond:
                self._cond_ini_short = -1
            return (False, False)

        long_condition = self._prev_long_cond and self._cond_ini_long == -1
        short_condition = self._prev_short_cond and self._cond_ini_short == 1

        if self._prev_long_cond:
            self._cond_ini_long = 1
        elif self._prev_short_cond:
            self._cond_ini_long = -1
        if self._prev_long_cond:
            self._cond_ini_short = 1
        elif self._prev_short_cond:
            self._cond_ini_short = -1

        self._prev_long_cond = long_cond
        self._prev_short_cond = short_cond
        return long_condition, short_condition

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

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._jma.reset()
        self._prev_jma = None
        self._rf = _RangeFilter(int(self.config.rf_period), float(self.config.rf_mult))
        self._adx = _ClassicAdx(int(self.config.adx_length))
        self._sar = _ParabolicSar(
            float(self.config.sar_start), float(self.config.sar_increment), float(self.config.sar_max)
        )
        self._rsi_up = _WiMa(int(self.config.rsi_length))
        self._rsi_dn = _WiMa(int(self.config.rsi_length))
        self._prev_src = None
        self._macd_fast = _PineEma(int(self.config.macd_fast))
        self._macd_slow = _PineEma(int(self.config.macd_slow))
        self._macd_signal = _PineEma(int(self.config.macd_signal))
        self._vol_sma = _Sma(int(self.config.volume_sma_length))
        self._cond_ini_long = 0
        self._cond_ini_short = 0
        self._prev_long_cond = False
        self._prev_short_cond = False
