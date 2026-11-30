from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "ema-sr-atr-hybrid-flip"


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


class EmaSrAtrHybridFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sr_lookback: PositiveInt = 9
    atr_length: PositiveInt = 14
    ema_fast: PositiveInt = 20
    ema_slow: PositiveInt = 50
    stop_atr_multiplier: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaSrAtrHybridFlip(Strategy):
    """EMA trend plus Donchian S/R breakout entries with ATR stop exits.

    FMZ index 3779 (Multi-Period-EMA-Trend-Following-with-Support-Resistance-Hybrid-Trading-System.md).
    Long when close breaks prior ``highest(high, 9)`` or trending EMA stack; short on mirror.
    ``strategy.exit`` stop distance ``atr * 10`` refreshed each bar from signal close.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The ATR stop is re-anchored to each bar's close, so an added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price. Stop exits latch (cancel
    open orders, keep closing) until flat with nothing pending. Both stops derive from the
    cached position and current bar, so they also protect a position found after a restart.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaSrAtrHybridFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_atr_multiplier < 0.1:
            raise ValueError("stop_atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.sr_lookback)
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_highest: float | None = None
        self._prev_lowest: float | None = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        if state is None:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_now = False
        if in_position and not self._exit_pending:
            if self._stop_price > 0.0 and (
                (is_long and low <= self._stop_price) or (is_short and high >= self._stop_price)
            ):
                exit_now = True
            elif self._pct_stop_hit(high, low, is_long=is_long):
                exit_now = True
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending():
            return

        atr = state["atr"]
        mult = float(self.config.stop_atr_multiplier)
        if state["long_signal"] and not is_long:
            side, stop = OrderSide.BUY, close - atr * mult
        elif state["short_signal"] and not is_short:
            side, stop = OrderSide.SELL, close + atr * mult
        else:
            if is_long and atr > 0.0:
                self._stop_price = close - atr * mult
            elif is_short and atr > 0.0:
                self._stop_price = close + atr * mult
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close, stop)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop = self._deferred_entry
        self._deferred_entry = None
        self._stop_price = 0.0
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, stop)

    def _open(self, side: OrderSide, price: float, stop: float) -> None:
        if self._enter(side, price):
            self._stop_price = stop

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._stop_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _pct_stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_highest = self._prev_highest
        prev_lowest = self._prev_lowest
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) >= int(self.config.sr_lookback):
            self._prev_highest = max(self._highs)
            self._prev_lowest = min(self._lows)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        atr = self._atr.update(high, low, close)
        if (
            atr is None
            or not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or prev_highest is None
            or prev_lowest is None
        ):
            return None
        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        is_trending = abs(ema_fast - ema_slow) > atr
        long_signal = close > prev_highest or (
            is_trending and ema_fast > ema_slow and close > ema_fast
        )
        short_signal = close < prev_lowest or (
            is_trending and ema_fast < ema_slow and close < ema_fast
        )
        if not trade:
            return {"long_signal": False, "short_signal": False, "atr": atr}
        return {"long_signal": long_signal, "short_signal": short_signal, "atr": atr}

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
        self._highs.clear()
        self._lows.clear()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._prev_highest = None
        self._prev_lowest = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
