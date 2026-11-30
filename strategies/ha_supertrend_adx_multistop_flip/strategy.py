from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ha-supertrend-adx-multistop-flip"


class _HeikinAshi:
    def __init__(self) -> None:
        self._ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self.open: float | None = None
        self.high: float | None = None
        self.low: float | None = None
        self.close: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> None:
        ha_close = (open_ + high + low + close) / 4.0
        if self._ha_open is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._ha_open + (self._prev_ha_close or ha_close)) / 2.0
        self._ha_open = ha_open
        self._prev_ha_close = ha_close
        self.open = ha_open
        self.close = ha_close
        self.high = max(high, ha_open, ha_close)
        self.low = min(low, ha_open, ha_close)

    def reset(self) -> None:
        self._ha_open = None
        self._prev_ha_close = None
        self.open = self.high = self.low = self.close = None


class _PineSupertrend:
    """Pine v5 ``ta.supertrend`` (direction -1 uptrend, 1 downtrend)."""

    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        previous_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        basic_upper = middle + self.factor * self.atr
        basic_lower = middle - self.factor * self.atr
        if self.supertrend is None:
            self.upper_band = basic_upper
            self.lower_band = basic_lower
            self.supertrend = basic_upper
            self.direction = 1
            return self.direction

        assert self.upper_band is not None
        assert self.lower_band is not None
        assert previous_close is not None
        previous_upper = self.upper_band
        previous_lower = self.lower_band
        previous_supertrend = self.supertrend
        self.lower_band = (
            basic_lower
            if basic_lower > previous_lower or previous_close < previous_lower
            else previous_lower
        )
        self.upper_band = (
            basic_upper
            if basic_upper < previous_upper or previous_close > previous_upper
            else previous_upper
        )
        if previous_supertrend == previous_upper:
            self.direction = -1 if close > self.upper_band else 1
        else:
            self.direction = 1 if close < self.lower_band else -1
        self.supertrend = self.lower_band if self.direction == -1 else self.upper_band
        return self.direction

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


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


class _DmiAdx:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.diplus = 0.0
        self.diminus = 0.0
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
        self.diplus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        self.diminus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = self.diplus + self.diminus
        dx = abs(self.diplus - self.diminus) / (1.0 if denom == 0.0 else denom)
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
        self.diplus = self.diminus = self.adx = 0.0
        self._initialized = False


class HaSupertrendAdxMultistopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    use_supertrend: bool = True
    use_adx_filter: bool = False
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    use_swing_stop: bool = False
    swing_lookback: PositiveInt = 3
    use_safety_net_stop: bool = True
    safety_net_pct: PositiveFloat = 5.0
    use_trailing_stop: bool = True
    trail_atr_multiplier: PositiveFloat = 2.0
    wick_threshold: PositiveFloat = 0.0001
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HaSupertrendAdxMultistopFlip(Strategy):
    """Wickless Heikin-Ashi entries with Supertrend filter and layered stops.

    FMZ index 4847 (Heiken-Ashi-Trend-Following-Strategy-Multi-Timeframe-Trend-
    Identification-System-with-Multi-Layer-Stop-Loss-Mechanism.md). HA wickless
    green/red candles for entry/exit; ``ta.supertrend`` on real OHLC; optional ADX
    filter (default off). Stops: ATR trail (on), insurance percent (on), swing
    (off). Pine bar order: entries, signal exits, swing, insurance, trail update.
    Heikin Ashi from bar OHLC. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. An entry signal against an open position closes it
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. At least one stop layer must stay enabled.
    A stop hit cancels open orders and closes reduce-only through a persistent latch
    until flat with nothing pending. After a restart without recorded stop state, the
    enabled stop layers are rebuilt from ``avg_px_open``; a net position without a
    strategy position record is closed. Only one close is issued per bar.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    latched stops and restart stop rebuild.
    """

    def __init__(self, config: HaSupertrendAdxMultistopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.safety_net_pct < 100:
            raise ValueError("safety_net_pct must be at least 0.1 and below 100")
        if config.trail_atr_multiplier < 0.1:
            raise ValueError("trail_atr_multiplier must be at least 0.1")
        if not (config.use_safety_net_stop or config.use_trailing_stop or config.use_swing_stop):
            raise ValueError("at least one stop layer must be enabled")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ha = _HeikinAshi()
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.supertrend_factor))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._dmi = _DmiAdx(int(config.adx_period))
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._trail_stop: float | None = None
        self._swing_stop: float | None = None
        self._safety_stop: float | None = None
        self._highest_since_entry: float | None = None
        self._lowest_since_entry: float | None = None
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
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        orphan = in_position and not self._restore_stops(is_long=is_long)
        if self._exit_pending or orphan:
            self._clear_stops()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        closing = False
        if state["long_entry"]:
            if is_short:
                self._flip(OrderSide.BUY, close, high, low)
                closing = True
            elif not is_long and not self._has_pending():
                self._enter(OrderSide.BUY, close, high, low)
        if state["short_entry"]:
            if is_long:
                self._flip(OrderSide.SELL, close, high, low)
                closing = True
            elif not is_short and not self._has_pending():
                self._enter(OrderSide.SELL, close, high, low)
        if closing:
            return

        if is_long and state["exit_long"]:
            self._close_position("exit long signal")
            return
        if is_short and state["exit_short"]:
            self._close_position("exit short signal")
            return

        if self.config.use_swing_stop and is_long and self._swing_stop is not None and low <= self._swing_stop:
            self._stop_exit("swing stop long")
            return
        if self.config.use_swing_stop and is_short and self._swing_stop is not None and high >= self._swing_stop:
            self._stop_exit("swing stop short")
            return

        if self.config.use_safety_net_stop and is_long and self._safety_stop is not None and low <= self._safety_stop:
            self._stop_exit("insurance stop long")
            return
        if self.config.use_safety_net_stop and is_short and self._safety_stop is not None and high >= self._safety_stop:
            self._stop_exit("insurance stop short")
            return

        if is_long and self._highest_since_entry is not None:
            self._highest_since_entry = max(self._highest_since_entry, high)
        if is_short and self._lowest_since_entry is not None:
            self._lowest_since_entry = min(self._lowest_since_entry, low)

        if self.config.use_trailing_stop and state["atr"] is not None:
            atr = state["atr"]
            if is_long and self._trail_stop is not None:
                trail_new = close - atr * float(self.config.trail_atr_multiplier)
                if trail_new > self._trail_stop:
                    self._trail_stop = trail_new
                if low <= self._trail_stop:
                    self._stop_exit("atr trail long")
            elif is_short and self._trail_stop is not None:
                trail_new = close + atr * float(self.config.trail_atr_multiplier)
                if trail_new < self._trail_stop:
                    self._trail_stop = trail_new
                if high >= self._trail_stop:
                    self._stop_exit("atr trail short")

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._ha.update(o, h, l, c)
        self._atr.update_raw(h, l, c)
        self._dmi.update(h, l, c)
        self._lows.append(l)
        self._highs.append(h)
        direction = self._supertrend.update(h, l, c)
        if (
            not trade
            or self._ha.open is None
            or self._ha.high is None
            or self._ha.low is None
            or self._ha.close is None
            or direction is None
            or not self._atr.initialized
        ):
            return None

        threshold = float(self.config.wick_threshold) * c
        no_bottom_wick = abs(min(self._ha.open, self._ha.close) - self._ha.low) <= threshold
        no_top_wick = abs(self._ha.high - max(self._ha.open, self._ha.close)) <= threshold
        is_green = self._ha.close > self._ha.open
        is_red = self._ha.close < self._ha.open
        is_uptrend = direction < 0
        is_downtrend = direction > 0
        adx_bull = self._dmi.diplus > self._dmi.diminus and self._dmi.adx > float(self.config.adx_threshold)
        adx_bear = self._dmi.diminus > self._dmi.diplus and self._dmi.adx > float(self.config.adx_threshold)

        long_entry = (
            is_green
            and no_bottom_wick
            and (not self.config.use_supertrend or is_uptrend)
            and (not self.config.use_adx_filter or adx_bull)
        )
        short_entry = (
            is_red
            and no_top_wick
            and (not self.config.use_supertrend or is_downtrend)
            and (not self.config.use_adx_filter or adx_bear)
        )
        exit_long = is_red and no_top_wick
        exit_short = is_green and no_bottom_wick
        swing_low = min(self._lows) if len(self._lows) == self._lows.maxlen else None
        swing_high = max(self._highs) if len(self._highs) == self._highs.maxlen else None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "exit_long": exit_long,
            "exit_short": exit_short,
            "atr": self._atr.value,
            "swing_low": swing_low,
            "swing_high": swing_high,
        }

    def _enter(self, side: OrderSide, close: float, high: float, low: float) -> None:
        del high, low
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._arm_stops(side, close)

    def _arm_stops(self, side: OrderSide, price: float) -> None:
        if side == OrderSide.BUY:
            self._highest_since_entry = price
            self._lowest_since_entry = None
            if self.config.use_trailing_stop and self._atr.initialized:
                self._trail_stop = price - float(self._atr.value) * float(self.config.trail_atr_multiplier)
            if self.config.use_swing_stop and len(self._lows) == self._lows.maxlen:
                self._swing_stop = min(self._lows)
            if self.config.use_safety_net_stop:
                self._safety_stop = price * (1.0 - float(self.config.safety_net_pct) / 100.0)
        else:
            self._lowest_since_entry = price
            self._highest_since_entry = None
            if self.config.use_trailing_stop and self._atr.initialized:
                self._trail_stop = price + float(self._atr.value) * float(self.config.trail_atr_multiplier)
            if self.config.use_swing_stop and len(self._highs) == self._highs.maxlen:
                self._swing_stop = max(self._highs)
            if self.config.use_safety_net_stop:
                self._safety_stop = price * (1.0 + float(self.config.safety_net_pct) / 100.0)

    def _restore_stops(self, *, is_long: bool) -> bool:
        """Rebuild missing stop state from avg_px_open; False when nothing can protect it."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return False
        if self._trail_stop is not None or self._swing_stop is not None or self._safety_stop is not None:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_stops(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        return (
            self._trail_stop is not None
            or self._swing_stop is not None
            or self._safety_stop is not None
        )

    def _clear_stops(self) -> None:
        self._trail_stop = None
        self._swing_stop = None
        self._safety_stop = None
        self._highest_since_entry = None
        self._lowest_since_entry = None

    def _close_position(self, _reason: str) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_stops()

    def _stop_exit(self, _reason: str) -> None:
        self._clear_stops()
        self._latch_exit(True)

    def _flip(self, side: OrderSide, close: float, high: float, low: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._close_position("opposite exit before flip")
        self._deferred_entry = (side, close, high, low)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, high, low = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, close, high, low)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_reset(self) -> None:
        self._ha.reset()
        self._supertrend.reset()
        self._atr.reset()
        self._dmi.reset()
        self._lows.clear()
        self._highs.clear()
        self._clear_stops()
        self._exit_pending = False
        self._deferred_entry = None
