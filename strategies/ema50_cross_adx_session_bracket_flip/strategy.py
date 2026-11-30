from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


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

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _Dmi:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.di_plus = 0.0
        self.di_minus = 0.0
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

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.di_plus = self.di_minus = self.adx = 0.0
        self._initialized = False


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema50-cross-adx-session-bracket-flip"


class Ema50CrossAdxSessionBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 200
    adx_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    start_hour: PositiveInt = 16
    start_minute: PositiveInt = 30
    end_hour: PositiveInt = 20
    end_minute: int = 0
    take_profit_ticks: PositiveInt = 600
    stop_loss_ticks: PositiveInt = 300
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class Ema50CrossAdxSessionBracketFlip(Strategy):
    """EMA50/200 price cross with DI filter, session hours, and tick brackets.

    FMZ index 4023 (Multi-Timeframe-Exponential-Moving-Average-Crossover-Strategy-with-Trend-Confirmation-System.md).
    Executable Pine: buy on ``crossover(close, ema50)`` with ema50>ema200, DI+>DI-, and session
    window 16:30-20:00; symmetric sell. Brackets use 600/300 ``syminfo.mintick`` offsets at entry.
    ADX threshold input is plot-only (not in entry conditions). Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``. Session hours are Pine literals as UTC clock.
    Managed ``order_fraction`` replaces full-size entries.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The tick bracket is recorded only when the opening order is
    submitted. An opposite signal closes the open position reduce-only first and defers
    the new entry (with its bracket) until ``on_position_closed`` proves the account flat
    with no pending orders. A bracket breach, or a position without a recorded bracket,
    cancels open orders and closes reduce-only through a persistent latch until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    unprotected-position exit and exit latch.
    """

    def __init__(self, config: Ema50CrossAdxSessionBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._dmi = _Dmi(int(config.adx_length), int(config.adx_smoothing))
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._tp_price = 0.0
        self._stop_price = 0.0
        self._side: str = "flat"
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, tuple[float, float]] | None = None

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
        buy_sig, sell_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending or (
            in_position
            and (self._side == "flat" or self._bracket_hit(high=high, low=low, long=is_long))
        ):
            # Bracket breach, or a position without a recorded bracket (unprotected).
            self._reset_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending() or (not buy_sig and not sell_sig):
            return

        side: OrderSide | None = None
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        levels = self._bracket_levels(side, close)
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, levels)
            self._reset_brackets()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close, levels)

    def _bracket_levels(self, side: OrderSide, close: float) -> tuple[float, float]:
        tick = float(self.instrument.price_increment)
        tp_off = int(self.config.take_profit_ticks) * tick
        sl_off = int(self.config.stop_loss_ticks) * tick
        if side == OrderSide.BUY:
            return close + tp_off, close - sl_off
        return close - tp_off, close + sl_off

    def _open(self, side: OrderSide, price: float, levels: tuple[float, float]) -> None:
        if self._enter(side, price):
            self._tp_price, self._stop_price = levels
            self._side = "long" if side == OrderSide.BUY else "short"

    def _within_hours(self, dt: datetime) -> bool:
        h, m = dt.hour, dt.minute
        sh, sm = int(self.config.start_hour), int(self.config.start_minute)
        eh, em = int(self.config.end_hour), int(self.config.end_minute)
        after_start = h > sh or (h == sh and m >= sm)
        before_end = h < eh or (h == eh and m <= em)
        return after_start and before_end

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._dmi.update(high, low, close)
        buy_sig = sell_sig = False
        if (
            trade
            and prev_close is not None
            and prev_fast is not None
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._dmi.initialized
        ):
            dt = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc)
            fast = float(self._ema_fast.value)
            slow = float(self._ema_slow.value)
            bull_x = crossed_over(prev_close, prev_fast, close, fast)
            bear_x = crossed_under(prev_close, prev_fast, close, fast)
            in_hours = self._within_hours(dt)
            buy_sig = (
                close > fast
                and fast > slow
                and bull_x
                and in_hours
                and self._dmi.di_plus > self._dmi.di_minus
            )
            sell_sig = (
                close < fast
                and fast < slow
                and bear_x
                and in_hours
                and self._dmi.di_minus > self._dmi.di_plus
            )
        self._prev_close = close
        self._prev_fast = float(self._ema_fast.value) if self._ema_fast.initialized else None
        return buy_sig, sell_sig

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._side == "flat":
            return False
        if long:
            return low <= self._stop_price or high >= self._tp_price
        return high >= self._stop_price or low <= self._tp_price

    def _reset_brackets(self) -> None:
        self._side = "flat"
        self._tp_price = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, levels = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, levels)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._dmi.reset()
        self._prev_close = None
        self._prev_fast = None
        self._reset_brackets()
