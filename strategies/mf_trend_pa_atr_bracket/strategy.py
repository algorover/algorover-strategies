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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mf-trend-pa-atr-bracket"
MIN_ATR_MULT = 0.1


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


class _AdxOnly:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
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
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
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
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value


class MfTrendPaAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 20
    ema_long_length: PositiveInt = 50
    sr_length: PositiveInt = 14
    fvg_lookback: PositiveInt = 10
    atr_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    volume_spike_mult: PositiveFloat = 1.5
    volume_spike_secondary: PositiveFloat = 1.2
    adx_threshold: PositiveFloat = 20.0
    sl_atr_mult: PositiveFloat = 2.0
    tp_atr_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MfTrendPaAtrBracket(Strategy):
    """Trend, price-action, volume, and ADX confluence with ATR brackets.

    FMZ index 3838 (Multi-Factor-Trend-Price-Action-Strategy-with-Dynamic-Risk-
    Management-System.md). Strong and weak buy/sell tiers from engulfing, hammer,
    FVG, EMA trend, ADX filter, and volume spike. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. Bracket
    exits (entry close -/+ ATR x multiplier) latch: cancel open orders and keep
    closing reduce-only until actually flat. After a restart without recorded
    brackets they are rebuilt from the actual average entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart-safe brackets and exit latch.
    """

    def __init__(self, config: MfTrendPaAtrBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("sl_atr_mult", "tp_atr_mult"):
            if float(getattr(config, name)) < MIN_ATR_MULT:
                raise ValueError(f"{name} must be >= {MIN_ATR_MULT}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._volume_ma = SimpleMovingAverage(int(config.ema_short_length))
        self._adx = _AdxOnly(int(config.adx_length), int(config.adx_length))
        self._atr = _WilderAtr(int(config.atr_length))
        sr = int(config.sr_length)
        self._highs_sr: deque[float] = deque(maxlen=sr)
        self._lows_sr: deque[float] = deque(maxlen=sr)
        self._highs10: deque[float] = deque(maxlen=10)
        self._lows10: deque[float] = deque(maxlen=10)
        self._bar_history: deque[tuple[float, float, float, float, float]] = deque(
            maxlen=int(config.fvg_lookback) + 2
        )
        self._prev_volume_ma: float | None = None
        self._prev_volume = 0.0
        self._bars_since_fvg_bull = 999
        self._bars_since_fvg_bear = 999
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        bracket_hit = in_position and not self._exit_pending and self._bracket_hit(high, low, is_long)
        if self._exit_pending or bracket_hit:
            if bracket_hit:
                self._reset_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _bracket_hit(self, high: float, low: float, is_long: bool) -> bool:
        """ATR stop/target from the entry close; rebuilt from avg_px_open after a restart."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0 or self._atr.value is None:
                # Net position without a recoverable entry: exit rather than hold unprotected.
                return True
            self._set_brackets(avg, is_long=is_long)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        prev = self._bar_history[-1] if self._bar_history else None
        self._bar_history.append((open_px, high, low, close, volume))
        self._highs_sr.append(high)
        self._lows_sr.append(low)
        self._highs10.append(high)
        self._lows10.append(low)
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        vol_ma_prev = float(self._volume_ma.value) if self._volume_ma.initialized else self._prev_volume_ma
        self._volume_ma.update_raw(volume)
        self._adx.update(high, low, close)
        atr_val = self._atr.update(high, low, close)

        long_sig = short_sig = False
        if (
            prev is not None
            and self._ema_short.initialized
            and self._ema_long.initialized
            and self._volume_ma.initialized
            and self._adx.initialized
            and atr_val is not None
            and len(self._highs_sr) == int(self.config.sr_length)
            and len(self._highs10) == 10
        ):
            p_open, p_high, p_low, p_close, _ = prev
            trend_bull = float(self._ema_short.value) > float(self._ema_long.value)
            trend_bear = float(self._ema_short.value) < float(self._ema_long.value)
            recent_high = max(self._highs_sr)
            recent_low = min(self._lows_sr)
            engulf_bull = (
                close > open_px
                and p_close < p_open
                and close > p_open
                and open_px < p_close
                and (close - open_px) > (p_open - p_close)
            )
            engulf_bear = (
                close < open_px
                and p_close > p_open
                and close < p_open
                and open_px > p_close
                and (open_px - close) > (p_close - p_open)
            )
            hammer = (
                low == min(self._lows10)
                and close > open_px
                and (close - low) > (high - low) * 0.6
                and trend_bull
            )
            inv_hammer = (
                high == max(self._highs10)
                and close < open_px
                and (high - close) > (high - low) * 0.6
                and trend_bear
            )
            fvg_bull = fvg_bear = False
            lb = int(self.config.fvg_lookback)
            if len(self._bar_history) > lb + 1:
                hist = list(self._bar_history)
                lag_high = hist[-(lb + 1)][1]
                lag_low = hist[-(lb + 1)][2]
                fvg_bull = lag_low > p_high and p_high < low
                fvg_bear = lag_high < p_low and p_low > high
            if fvg_bull:
                self._bars_since_fvg_bull = 0
            else:
                self._bars_since_fvg_bull += 1
            if fvg_bear:
                self._bars_since_fvg_bear = 0
            else:
                self._bars_since_fvg_bear += 1
            vol_ma = float(self._volume_ma.value)
            vol_spike = volume > vol_ma * float(self.config.volume_spike_mult) and (
                vol_ma_prev is not None and self._prev_volume > vol_ma_prev * float(self.config.volume_spike_secondary)
            )
            trending = self._adx.adx > float(self.config.adx_threshold)
            strong_buy = (
                fvg_bull
                and self._bars_since_fvg_bull <= 5
                and engulf_bull
                and trend_bull
                and vol_spike
                and trending
            )
            weak_buy = (engulf_bull or hammer) and close > recent_low and vol_spike and trending
            strong_sell = (
                fvg_bear
                and self._bars_since_fvg_bear <= 5
                and engulf_bear
                and trend_bear
                and vol_spike
                and trending
            )
            weak_sell = (engulf_bear or inv_hammer) and close < recent_high and vol_spike and trending
            long_sig = strong_buy or weak_buy
            short_sig = strong_sell or weak_sell

        self._prev_volume = volume
        self._prev_volume_ma = float(self._volume_ma.value) if self._volume_ma.initialized else self._prev_volume_ma
        return long_sig, short_sig

    def _set_brackets(self, entry: float, *, is_long: bool) -> None:
        atr_val = self._atr.value or 0.0
        sl = atr_val * float(self.config.sl_atr_mult)
        tp = atr_val * float(self.config.tp_atr_mult)
        if is_long:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._set_brackets(price, is_long=side == OrderSide.BUY)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs_sr.clear()
        self._lows_sr.clear()
        self._highs10.clear()
        self._lows10.clear()
        self._bar_history.clear()
        self._bars_since_fvg_bull = 999
        self._bars_since_fvg_bear = 999
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
