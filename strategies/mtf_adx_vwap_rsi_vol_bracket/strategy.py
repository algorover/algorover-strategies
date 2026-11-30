from __future__ import annotations

from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-adx-vwap-rsi-vol-bracket"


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

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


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

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class MtfAdxVwapRsiVolBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    ema_length: PositiveInt = 20
    adx_length: PositiveInt = 14
    rsi_length: PositiveInt = 21
    atr_length: PositiveInt = 14
    volume_length: PositiveInt = 20
    adx_threshold: PositiveFloat = 25.0
    long_rsi_prev_max: PositiveFloat = 45.0
    long_rsi_min: PositiveFloat = 40.0
    short_rsi_prev_min: PositiveFloat = 55.0
    short_rsi_max: PositiveFloat = 60.0
    long_volume_ratio: PositiveFloat = 0.7
    short_volume_ratio: PositiveFloat = 0.8
    stop_atr_mult: PositiveFloat = 1.5
    fibonacci_level: PositiveFloat = 1.618
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfAdxVwapRsiVolBracket(Strategy):
    """ADX trend plus 4h VWAP/EMA pullback entries with ATR brackets.

    FMZ index 3809 (Multi-Period-Trend-Confirmation-Dynamic-Risk-Control-Quantitative-Trading-Strategy.md).
    Executable Pine: EMA20 + ADX>25 trend filter; entry when prior close is below 4h EMA or
    4h VWAP with RSI cross band and sub-average volume; ATR stop and VWAP/fib limits refreshed
    each bar. LSTM/plot bands omitted. Source ``period: 1h`` with ``request.security(..., \"240\",
    ...)`` → ``1-HOUR`` + ``4-HOUR`` feeds.
    2026-08-17 review: short fib limit above price triggers on high breach, not low.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction`` that stood in for Pine equity-risk qty). A
    reversal closes the open side reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending. The ATR stop is re-anchored to
    the close every bar, so the added ``stop_loss_pct`` closes when a completed bar
    breaches that distance from the actual average entry (so it also covers a restart);
    a net position without a strategy position record is closed. Bracket and risk exits
    latch until flat with nothing pending. The Nautilus RSI value is on a 0-1 scale while
    the thresholds are 0-100; the port keeps that comparison.
    """

    def __init__(self, config: MtfAdxVwapRsiVolBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._adx = _AdxOnly(int(config.adx_length), int(config.adx_length))
        self._vol_sma = SimpleMovingAverage(int(config.volume_length))
        self._htf_ema = ExponentialMovingAverage(int(config.ema_length))
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._vwap = 0.0
        self._htf_session_date = None
        self._htf_session_pv = 0.0
        self._htf_session_volume = 0.0
        self._htf_vwap = 0.0
        self._htf_ema_val = 0.0
        self._htf_ready = False
        self._prev_close: float | None = None
        self._prev_rsi: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._fib_target_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._risk_exit_hit(high, low, is_long=is_long)
            or self._bracket_hit(high=high, low=low, is_long=is_long)
        )
        if exit_hit:
            self._clear_brackets()
            is_long = is_short = False

        long_sig, short_sig = self._advance_chart(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        if long_sig and not is_long:
            self._refresh_brackets(close, high, low, long=True)
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._refresh_brackets(close, high, low, long=False)
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        session_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            timezone.utc,
        ).date()
        if session_date != self._htf_session_date:
            self._htf_session_date = session_date
            self._htf_session_pv = 0.0
            self._htf_session_volume = 0.0
        self._htf_session_pv += close * volume
        self._htf_session_volume += volume
        self._htf_vwap = (
            self._htf_session_pv / self._htf_session_volume
            if self._htf_session_volume > 0.0
            else close
        )
        self._htf_ema.update_raw(close)
        if self._htf_ema.initialized:
            self._htf_ema_val = float(self._htf_ema.value)
            self._htf_ready = True

    def _advance_chart(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        session_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            timezone.utc,
        ).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        self._session_pv += close * volume
        self._session_volume += volume
        self._vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

        prev_close = self._prev_close
        prev_rsi = self._prev_rsi
        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._adx.update(high, low, close)
        self._vol_sma.update_raw(volume)

        long_sig = short_sig = False
        if (
            trade
            and self._ema.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and self._adx.initialized
            and self._vol_sma.initialized
            and self._htf_ready
            and prev_close is not None
            and prev_rsi is not None
        ):
            rsi_val = float(self._rsi.value)
            adx_val = self._adx.adx
            vol_avg = float(self._vol_sma.value)
            ema_val = float(self._ema.value)
            bull_trend = close > ema_val and adx_val > float(self.config.adx_threshold)
            bear_trend = close < ema_val and adx_val > float(self.config.adx_threshold)
            htf_pullback_long = prev_close < self._htf_ema_val or prev_close < self._htf_vwap
            htf_pullback_short = prev_close > self._htf_ema_val or prev_close > self._htf_vwap
            long_sig = (
                bull_trend
                and htf_pullback_long
                and prev_rsi < float(self.config.long_rsi_prev_max)
                and rsi_val > float(self.config.long_rsi_min)
                and volume < vol_avg * float(self.config.long_volume_ratio)
            )
            short_sig = (
                bear_trend
                and htf_pullback_short
                and prev_rsi > float(self.config.short_rsi_prev_min)
                and rsi_val < float(self.config.short_rsi_max)
                and volume < vol_avg * float(self.config.short_volume_ratio)
            )
            if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
                self.config.instrument_id,
            ):
                self._refresh_brackets(close, high, low, long=self.portfolio.is_net_long(self.config.instrument_id))

        if self._rsi.initialized:
            self._prev_rsi = float(self._rsi.value)
        self._prev_close = close
        return long_sig, short_sig

    def _refresh_brackets(self, close: float, high: float, low: float, *, long: bool) -> None:
        if not self._atr.initialized:
            return
        atr = float(self._atr.value)
        stop_dist = atr * float(self.config.stop_atr_mult)
        fib_ext = float(self.config.fibonacci_level) * (high - low)
        if long:
            self._stop_price = close - stop_dist
            self._take_profit_price = self._vwap + atr
            self._fib_target_price = close + fib_ext
        else:
            self._stop_price = close + stop_dist
            self._take_profit_price = self._vwap - atr
            self._fib_target_price = close + fib_ext

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        if is_long:
            stop_hit = low <= self._stop_price
            tp_hit = (
                (self._take_profit_price > 0.0 and high >= self._take_profit_price)
                or (self._fib_target_price > 0.0 and high >= self._fib_target_price)
            )
            return stop_hit or tp_hit
        stop_hit = high >= self._stop_price
        tp_hit = (
            (self._take_profit_price > 0.0 and low <= self._take_profit_price)
            or (self._fib_target_price > 0.0 and high >= self._fib_target_price)
        )
        return stop_hit or tp_hit

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._fib_target_price = 0.0

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._rsi.reset()
        self._atr.reset()
        self._adx.reset()
        self._vol_sma.reset()
        self._htf_ema.reset()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._vwap = 0.0
        self._htf_session_date = None
        self._htf_session_pv = 0.0
        self._htf_session_volume = 0.0
        self._htf_vwap = 0.0
        self._htf_ema_val = 0.0
        self._htf_ready = False
        self._prev_close = None
        self._prev_rsi = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
