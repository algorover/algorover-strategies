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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-fib-abcd-bracket"


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        ph = highs[center] if highs[center] >= max(highs[:center] + highs[center + 1 :]) else None
        pl = lows[center] if lows[center] <= min(lows[:center] + lows[center + 1 :]) else None
        return ph, pl

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class PivotFibAbcdBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_len: PositiveInt = 5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotFibAbcdBracket(Strategy):
    """Pivot ABCD Fibonacci retracement bracket strategy.

    FMZ index 3467 (Pivot-Point-and-Fibonacci-Retracement-Based-Automatic-Trend-Following-Strategy.md).
    Executable Pine confirms ABCD pivot sequences with Fib ratio windows, enters long/short on
    independent ``if`` legs, and exits via ``strategy.exit`` stop/limit (TR stop, 1.5R target,
    capped by prior pivot). Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    2026-08-14 review: shortratio2 denominator aligned to Pine ``(oldph - currpl)``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction`` that stood in for Pine sizing). A signal against an open
    position closes reduce-only first and the entry (with its brackets) opens only in
    ``on_position_closed`` once flat with nothing pending. The source TR stop / 1.5R
    target bracket, fixed at entry, is the loss exit; a hit, a position whose bracket
    state is missing (e.g. after a restart) or belongs to the other side, or a net
    position without a strategy position record latches reduce-only closes until flat
    with nothing pending.
    """

    def __init__(self, config: PivotFibAbcdBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        pivot_len = int(config.pivot_len)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotTracker(pivot_len, pivot_len)
        self._bar_index = -1
        self._prev_close: float | None = None
        self._currph = 0.0
        self._currphb = 0
        self._oldph = 0.0
        self._oldphb = 0
        self._currpl = 0.0
        self._currplb = 0
        self._oldpl = 0.0
        self._oldplb = 0
        self._signal_id = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_long: bool | None = None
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
        long_sig, short_sig = self._advance(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        # Long and short ABCD forms need opposite pivot orders, so they never coincide.
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        tr = self._true_range(bar)
        if is_long or is_short:
            # Close first; the entry opens only once the account is flat.
            self._deferred_entry = (side, close, tr)
            self.close_all_positions(trade_id, reduce_only=True)
        else:
            self._open(side, close, tr)

    def _open(self, side: OrderSide, close: float, tr: float) -> None:
        if not self._enter(side, close):
            return
        if side == OrderSide.BUY:
            self._set_long_brackets(close=close, tr=tr)
        else:
            self._set_short_brackets(close=close, tr=tr)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        self._bar_index += 1
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ph, pl = self._pivots.update(high, low)
        pivot_len = int(self.config.pivot_len)

        if ph is not None:
            self._oldph = self._currph
            self._oldphb = self._currphb
            self._currph = ph
            self._currphb = self._bar_index - pivot_len
        elif pl is not None:
            self._oldpl = self._currpl
            self._oldplb = self._currplb
            self._currpl = pl
            self._currplb = self._bar_index - pivot_len

        long_sig = short_sig = False
        if trade and self._oldph > 0.0 and self._oldpl > 0.0 and self._currph > 0.0 and self._currpl > 0.0:
            formlong = (
                self._oldphb < self._oldplb
                and self._oldpl < self._currphb
                and self._currphb < self._currplb
            )
            if formlong:
                denom = self._oldph - self._oldpl
                if denom != 0.0:
                    longratio1 = (self._currph - self._oldpl) / denom
                    longratio2 = (self._currph - self._currpl) / (self._currph - self._oldpl)
                    long_sig = (
                        0.5 < longratio1 < 0.7
                        and 1.1 < longratio2 < 1.35
                        and close < self._oldph
                        and close > self._currpl
                        and self._signal_id != self._oldplb
                    )
                    if long_sig:
                        self._signal_id = self._oldplb

            formshort = (
                self._oldplb < self._oldphb
                and self._oldphb < self._currplb
                and self._currplb < self._currphb
            )
            if formshort:
                denom1 = self._oldph - self._oldpl
                denom2 = self._oldph - self._currpl
                if denom1 != 0.0 and denom2 != 0.0:
                    shortratio1 = (self._oldph - self._currpl) / denom1
                    shortratio2 = (self._currph - self._currpl) / denom2
                    short_sig = (
                        0.5 < shortratio1 < 0.7
                        and 1.1 < shortratio2 < 1.35
                        and close > self._oldpl
                        and close < self._currph
                        and self._signal_id != self._oldphb
                    )
                    if short_sig:
                        self._signal_id = self._oldphb

        self._prev_close = close
        return long_sig, short_sig

    def _true_range(self, bar: Bar) -> float:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._prev_close is None:
            return high - low
        return max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))

    def _set_long_brackets(self, *, close: float, tr: float) -> None:
        self._stop_price = self._currpl - tr
        long_tp = ((close - self._stop_price) * 1.5) + close
        self._take_profit_price = min(long_tp, self._oldph)
        self._bracket_long = True

    def _set_short_brackets(self, *, close: float, tr: float) -> None:
        self._stop_price = self._currph + tr
        short_tp = close - ((self._stop_price - close) * 1.5)
        self._take_profit_price = max(short_tp, self._oldpl)
        self._bracket_long = False

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_long = None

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._bracket_long is None or self._bracket_long != is_long:
            # No bracket for this position (restart or rejected state): exit, never hold unprotected.
            return True
        return self._bracket_hit(long=is_long, high=high, low=low)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, tr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, tr)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._bar_index = -1
        self._prev_close = None
        self._currph = self._oldph = self._currpl = self._oldpl = 0.0
        self._currphb = self._oldphb = self._currplb = self._oldplb = 0
        self._signal_id = 0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
