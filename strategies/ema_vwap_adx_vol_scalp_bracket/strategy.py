from __future__ import annotations

from datetime import datetime, timedelta, timezone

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


STRATEGY_SLUG = "ema-vwap-adx-vol-scalp-bracket"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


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


class _PineDmiAdx:
    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._plus = _WilderRma(di_length)
        self._minus = _WilderRma(di_length)
        self._tr = _WilderRma(di_length)
        self._adx = _WilderRma(adx_smoothing)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        tr_r = self._tr.update(tr)
        if plus_r is None or minus_r is None or tr_r is None or tr_r == 0.0:
            return None
        plus_di = 100.0 * plus_r / tr_r
        minus_di = 100.0 * minus_r / tr_r
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return None
        self.adx = adx_r
        return self.adx


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaVwapAdxVolScalpBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    ema_short_length: PositiveInt = 9
    ema_long_length: PositiveInt = 21
    htf_ema_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_long_min: PositiveFloat = 55.0
    rsi_short_max: PositiveFloat = 45.0
    atr_length: PositiveInt = 14
    adx_length: PositiveInt = 20
    adx_smoothing: PositiveInt = 14
    adx_min: PositiveFloat = 25.0
    volume_avg_length: PositiveInt = 10
    volume_multiplier: PositiveFloat = 1.5
    stop_atr_mult: PositiveFloat = 1.5
    target_atr_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaVwapAdxVolScalpBracket(Strategy):
    """EMA cross with VWAP, RSI, ADX, HTF EMA50 and volume spike ATR bracket entries.

    FMZ index 4312 (Multi-Filter-Trend-Breakthrough-Smart-Moving-Average-Trading-Strategy.md).
    Pine long on EMA9/21 cross up with close>VWAP, RSI>55, ADX>25, close>15m EMA50 and
    volume spike; short mirror. Nautilus RSI is 0-1 and is multiplied by 100 before
    those 0-100 thresholds. Entry only when flat; 1.5×ATR stop and 3×ATR target.
    Source ``period: 1h`` + ``request.security(..., \"15\", ema50)`` → ``1-HOUR`` + ``15-MINUTE``.

    Openings go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (flat, no pending orders). The ATR stop is fixed at entry
    (not re-anchored) and is the loss exit; a stop or target hit cancels open orders
    and closes reduce-only through a latch that repeats until actually flat with no
    pending orders. After a restart with an open position but no recorded bracket, the
    bracket is rebuilt from the actual ``avg_px_open`` and the current ATR, or the
    position is closed through the latch when ATR is unavailable.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, bracket
    rebuild after restart.
    Changelog 2026-11-02: RSI thresholds use the 0-100 scale.
    """

    def __init__(self, config: EmaVwapAdxVolScalpBracketConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._htf_ema = ExponentialMovingAverage(int(config.htf_ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = _WilderAtr(int(config.atr_length))
        self._adx = _PineDmiAdx(int(config.adx_length), int(config.adx_smoothing))
        self._vol_sma = SimpleMovingAverage(int(config.volume_avg_length))
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._vwap = 0.0
        self._htf_ema_val = 0.0
        self._htf_ready = False
        self._prev_short: float | None = None
        self._prev_long: float | None = None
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
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._advance_chart(data, trade=False)
        elif data.bar_type == self.htf_bar_type:
            self._advance_htf(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        in_position = is_long or is_short
        if in_position and not self._exit_pending and not self._has_bracket():
            self._rebuild_bracket(is_long=is_long)
        if in_position and not self._exit_pending and self._bracket_hit(high=high, low=low):
            self._exit_pending = True
        if self._exit_pending:
            self._clear_brackets()
            if self._latch_exit():
                self._advance_chart(bar, trade=False)
                return
            is_long = is_short = False

        if is_long or is_short or self._has_pending():
            self._advance_chart(bar, trade=False)
            return

        signals = self._advance_chart(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig = signals
        atr_val = self._atr.value
        if long_sig and atr_val is not None:
            if self._enter(OrderSide.BUY, close):
                self._seed_brackets(OrderSide.BUY, close, atr_val)
        elif short_sig and atr_val is not None:
            if self._enter(OrderSide.SELL, close):
                self._seed_brackets(OrderSide.SELL, close, atr_val)

    def _has_bracket(self) -> bool:
        return self._stop_price > 0.0 or self._take_profit_price > 0.0

    def _rebuild_bracket(self, *, is_long: bool) -> None:
        """Restore the ATR bracket from the actual fill, or latch-close if undefined."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        atr_val = self._atr.value
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0 or atr_val is None or atr_val <= 0.0:
            self._exit_pending = True
            return
        self._seed_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry, float(atr_val))

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf_ema.update_raw(close)
        if self._htf_ema.initialized:
            self._htf_ema_val = float(self._htf_ema.value)
            self._htf_ready = True

    def _advance_chart(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
        if self._session_date != ts:
            self._session_date = ts
            self._session_pv = 0.0
            self._session_volume = 0.0
        self._session_pv += close * volume
        self._session_volume += volume
        self._vwap = close if self._session_volume == 0.0 else self._session_pv / self._session_volume

        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update(high, low, close)
        self._adx.update(high, low, close)
        self._vol_sma.update_raw(volume)

        if (
            not self._ema_short.initialized
            or not self._ema_long.initialized
            or not self._rsi.initialized
            or self._atr.value is None
            or self._adx.adx is None
            or not self._vol_sma.initialized
            or not self._htf_ready
        ):
            return None

        short_val = float(self._ema_short.value)
        long_val = float(self._ema_long.value)
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._prev_short = short_val
        self._prev_long = long_val
        if prev_short is None or prev_long is None:
            return None
        if not trade:
            return None

        rsi = float(self._rsi.value) * 100.0
        adx = float(self._adx.adx)
        vol_avg = float(self._vol_sma.value)
        vol_ok = volume > vol_avg * float(self.config.volume_multiplier)
        cross_up = _crossed_over(prev_short, prev_long, short_val, long_val)
        cross_down = _crossed_under(prev_short, prev_long, short_val, long_val)
        long_sig = (
            cross_up
            and close > self._vwap
            and rsi > float(self.config.rsi_long_min)
            and adx > float(self.config.adx_min)
            and close > self._htf_ema_val
            and vol_ok
        )
        short_sig = (
            cross_down
            and close < self._vwap
            and rsi < float(self.config.rsi_short_max)
            and adx > float(self.config.adx_min)
            and close < self._htf_ema_val
            and vol_ok
        )
        return long_sig, short_sig

    def _seed_brackets(self, side: OrderSide, entry: float, atr_val: float) -> None:
        stop_mult = float(self.config.stop_atr_mult)
        target_mult = float(self.config.target_atr_mult)
        if side == OrderSide.BUY:
            self._stop_price = entry - stop_mult * atr_val
            self._take_profit_price = entry + target_mult * atr_val
        else:
            self._stop_price = entry + stop_mult * atr_val
            self._take_profit_price = entry - target_mult * atr_val

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        if self.portfolio.is_net_short(self.config.instrument_id):
            return high >= self._stop_price or low <= self._take_profit_price
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ema_short.reset()
        self._ema_long.reset()
        self._htf_ema.reset()
        self._rsi.reset()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._adx = _PineDmiAdx(int(self.config.adx_length), int(self.config.adx_smoothing))
        self._vol_sma.reset()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._vwap = 0.0
        self._htf_ema_val = 0.0
        self._htf_ready = False
        self._prev_short = None
        self._prev_long = None
        self._clear_brackets()
