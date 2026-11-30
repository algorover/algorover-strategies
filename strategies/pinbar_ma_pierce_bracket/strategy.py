from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import atan, degrees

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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pinbar-ma-pierce-bracket"


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class PinbarMaPierceBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 20
    slow_ma_period: PositiveInt = 50
    atr_period: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.9
    reward_risk_ratio: PositiveFloat = 3.1
    use_ma_slope: bool = True
    bull_slope_deg: float = 1.0
    bear_slope_deg: float = -1.0
    exit_on_ma_recross: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PinbarMaPierceBracket(Strategy):
    """Pin bar pierce through dual SMA trend with ATR bracket and MA exit.

    FMZ index 3512 (Fundamental-Pinbar-Trading-Strategy.md). Long when five-bar
    fast>slow trend, bullish pin bar, and pierce through fast/slow SMA; short
    symmetric. Optional fast-SMA slope filter (default on). Pine ``stop=high[1]``
    buy-stop approximated when ``high >= high[1]``; bracket from prior bar ATR.
    MA crossunder/over exit when enabled. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. The managed capital fraction replaces Pine equity-risk
    sizing; ``ent_canc`` pending cancel omitted (bar-only market fill).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The ATR stop fixed at entry is the loss exit; stop, target and
    MA-recross exits cancel open orders and close reduce-only, latching until flat with
    nothing pending. An open position without bracket state (for example after a
    restart) is closed through the same latch because the entry-bar ATR stop cannot be
    rebuilt from the preset alone.

    Changelog 2026-08-14: initial port.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: PinbarMaPierceBracketConfig) -> None:
        super().__init__(config)
        if config.fast_ma_period >= config.slow_ma_period:
            raise ValueError("fast_ma_period must be less than slow_ma_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_ma_period))
        self._slow = SimpleMovingAverage(int(config.slow_ma_period))
        self._atr = WilderAtr(int(config.atr_period))
        self._fast_history: deque[float] = deque(maxlen=5)
        self._slow_history: deque[float] = deque(maxlen=5)
        self._prev_bar: Bar | None = None
        self._prev_fast: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_now = False
        if in_position and not self._exit_pending:
            exit_now = self._bracket_hit(high, low, is_long=is_long)
            if signals is not None and (
                (signals["long_exit"] and is_long) or (signals["short_exit"] and is_short)
            ):
                exit_now = True
        if self._exit_pending or exit_now:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        prev = self._prev_bar
        if prev is None:
            return
        prev_high = prev.high.as_double()
        prev_low = prev.low.as_double()
        prev_atr = signals["prev_atr"]
        entry = None
        if signals["long_entry"] and not is_long and high >= prev_high and prev_atr is not None:
            stop = prev_low - prev_atr * float(self.config.atr_stop_mult)
            risk = prev_high - stop
            if risk > 0.0:
                entry = (OrderSide.BUY, close, stop,
                         prev_high + float(self.config.reward_risk_ratio) * risk)
        elif signals["short_entry"] and not is_short and low <= prev_low and prev_atr is not None:
            stop = prev_high + prev_atr * float(self.config.atr_stop_mult)
            risk = stop - prev_low
            if risk > 0.0:
                entry = (OrderSide.SELL, close, stop,
                         prev_low - float(self.config.reward_risk_ratio) * risk)
        if entry is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        self._enter(side, price)
        self._stop_price = stop
        self._take_profit_price = take_profit

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            # Open position without bracket state (e.g. after a restart): exit, never hold
            # unprotected.
            return True
        if is_long:
            return low <= self._stop_price or (
                self._take_profit_price > 0.0 and high >= self._take_profit_price
            )
        return high >= self._stop_price or (
            self._take_profit_price > 0.0 and low <= self._take_profit_price
        )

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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool | float | None] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_atr = self._atr.value

        self._fast.update_raw(c)
        self._slow.update_raw(c)
        self._atr.update(h, l, c)
        if not self._fast.initialized or not self._slow.initialized or not self._atr.initialized:
            self._prev_bar = bar
            return None

        fast_val = float(self._fast.value)
        slow_val = float(self._slow.value)
        self._fast_history.append(fast_val)
        self._slow_history.append(slow_val)
        if len(self._fast_history) < 5:
            self._prev_bar = bar
            self._prev_fast = fast_val
            return None

        sma_up = all(self._fast_history[i] > self._slow_history[i] for i in range(5))
        sma_dn = all(self._fast_history[i] < self._slow_history[i] for i in range(5))

        span = h - l
        if span <= 0.0:
            self._prev_bar = bar
            self._prev_fast = fast_val
            return None
        bullish_pin = (c > o and (o - l) > 0.66 * span) or (c < o and (c - l) > 0.66 * span)
        bearish_pin = (c > o and (h - c) > 0.66 * span) or (c < o and (h - o) > 0.66 * span)
        bull_pierce = (l < fast_val and o > fast_val and c > fast_val) or (
            l < slow_val and o > slow_val and c > slow_val
        )
        bear_pierce = (h > fast_val and o < fast_val and c < fast_val) or (
            h > slow_val and o < slow_val and c < slow_val
        )

        sloping_up = sloping_dn = True
        if self.config.use_ma_slope and prev_fast is not None and self._atr.value:
            slope_deg = degrees(atan((fast_val - prev_fast) / self._atr.value))
            sloping_up = slope_deg > float(self.config.bull_slope_deg)
            sloping_dn = slope_deg < float(self.config.bear_slope_deg)

        long_entry = sma_up and bullish_pin and bull_pierce and (
            sloping_up if self.config.use_ma_slope else True
        )
        short_entry = sma_dn and bearish_pin and bear_pierce and (
            sloping_dn if self.config.use_ma_slope else True
        )
        long_exit = short_exit = False
        if prev_fast is not None and self.config.exit_on_ma_recross:
            prev_slow = self._slow_history[-2] if len(self._slow_history) >= 2 else slow_val
            long_exit = prev_fast >= prev_slow and fast_val < slow_val
            short_exit = prev_fast <= prev_slow and fast_val > slow_val

        self._prev_bar = bar
        self._prev_fast = fast_val

        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_exit": long_exit,
            "short_exit": short_exit,
            "prev_atr": prev_atr,
        }

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._fast_history.clear()
        self._slow_history.clear()
        self._prev_bar = None
        self._prev_fast = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
