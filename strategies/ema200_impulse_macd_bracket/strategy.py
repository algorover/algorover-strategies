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


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class PineSmma:
    """Pine ``calc_smma``: SMA seed then SMMA recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> None:
        if self.value is None:
            self._seed.append(src)
            if len(self._seed) >= self.period:
                self.value = sum(self._seed) / self.period
            return
        p = self.period
        self.value = (self.value * (p - 1) + src) / p


class PineZlema:
    """Pine ``calc_zlema`` via double EMA lag correction."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._ema1: float | None = None
        self._ema2: float | None = None

    @property
    def initialized(self) -> bool:
        return self._ema1 is not None and self._ema2 is not None

    def update(self, src: float) -> float | None:
        self._ema1 = ema_next(self._ema1, src, self.period)
        if self._ema1 is None:
            return None
        self._ema2 = ema_next(self._ema2, self._ema1, self.period)
        if self._ema2 is None:
            return None
        return self._ema1 + (self._ema1 - self._ema2)


STRATEGY_SLUG = "ema200-impulse-macd-bracket"


class Ema200ImpulseMacdBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema200_length: PositiveInt = 200
    ema_length: PositiveInt = 34
    signal_length: PositiveInt = 9
    stop_loss_period: PositiveInt = 20
    take_profit_rr: PositiveFloat = 1.5
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema200ImpulseMacdBracket(Strategy):
    """EMA200 trend filter with Impulse MACD crossover bracket exits.

    FMZ index 3420 (Strategy-Based-on-Exponential-Moving-Average-and-MACD-Indicator.md).
    Executable Pine: long when ``close > ema200`` and negative impulse MACD crosses above
    its SMA signal; short on symmetric crossunder below ema200. Brackets use rolling
    ``lowest/highest`` stop and 1.5R limit refreshed every bar from current close (Pine
    ``strategy.exit`` re-submits each bar). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-14: per-bar bracket refresh while holding.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. An opposite signal closes reduce-only first
    and opens in ``on_position_closed`` only when flat with no pending orders. A
    bracket hit cancels open orders and closes reduce-only, latching until flat with
    nothing pending; no entry is taken on that bar.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    flip and bracket exit latch.
    """

    def __init__(self, config: Ema200ImpulseMacdBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema200: float | None = None
        self._hi_smma = PineSmma(int(config.ema_length))
        self._lo_smma = PineSmma(int(config.ema_length))
        self._mi_zlema = PineZlema(int(config.ema_length))
        self._impulse_hist: deque[float] = deque(maxlen=int(config.signal_length))
        self._impulse_macd = 0.0
        self._impulse_ready = False
        self._prev_impulse: float | None = None
        self._prev_signal: float | None = None
        sl = int(config.stop_loss_period)
        self._lows: deque[float] = deque(maxlen=sl)
        self._highs: deque[float] = deque(maxlen=sl)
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
            self._advance(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, allow_orders=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if in_position:
            self._refresh_brackets(close, long=is_long)
            if self._bracket_hit(long=is_long, high=high, low=low):
                self._clear_brackets()
                self._latch_exit(True)
                return

        if long_sig:
            side = OrderSide.BUY
        elif short_sig:
            side = OrderSide.SELL
        else:
            return
        wants_long = side == OrderSide.BUY
        if (wants_long and is_long) or (not wants_long and is_short):
            self._refresh_brackets(close, long=wants_long)
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)
        self._refresh_brackets(price, long=side == OrderSide.BUY)

    def _advance(self, bar: Bar, *, allow_orders: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0

        self._ema200 = ema_next(self._ema200, close, int(self.config.ema200_length))
        self._hi_smma.update(high)
        self._lo_smma.update(low)
        mi = self._mi_zlema.update(hlc3)

        long_sig = short_sig = False
        if mi is not None and self._hi_smma.initialized and self._lo_smma.initialized:
            hi = self._hi_smma.value
            lo = self._lo_smma.value
            assert hi is not None and lo is not None
            if mi > hi:
                impulse = mi - hi
            elif mi < lo:
                impulse = mi - lo
            else:
                impulse = 0.0
            self._impulse_macd = impulse
            self._impulse_hist.append(impulse)
            if len(self._impulse_hist) >= int(self.config.signal_length):
                signal = sum(self._impulse_hist) / len(self._impulse_hist)
                if (
                    allow_orders
                    and self._ema200 is not None
                    and self._prev_impulse is not None
                    and self._prev_signal is not None
                ):
                    long_sig = (
                        close > self._ema200
                        and impulse < 0
                        and signal < 0
                        and crossed_over(self._prev_impulse, self._prev_signal, impulse, signal)
                    )
                    short_sig = (
                        close < self._ema200
                        and impulse > 0
                        and signal > 0
                        and crossed_under(self._prev_impulse, self._prev_signal, impulse, signal)
                    )
                self._prev_impulse = impulse
                self._prev_signal = signal
                self._impulse_ready = True

        self._lows.append(low)
        self._highs.append(high)
        return long_sig, short_sig

    def _refresh_brackets(self, close: float, *, long: bool) -> None:
        if long:
            stop = min(self._lows) if self._lows else close * 0.99
            self._stop_price = stop
            self._take_profit_price = close + (close - stop) * float(self.config.take_profit_rr)
        else:
            stop = max(self._highs) if self._highs else close * 1.01
            self._stop_price = stop
            self._take_profit_price = close - (stop - close) * float(self.config.take_profit_rr)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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
        self._ema200 = None
        self._hi_smma = PineSmma(int(self.config.ema_length))
        self._lo_smma = PineSmma(int(self.config.ema_length))
        self._mi_zlema = PineZlema(int(self.config.ema_length))
        self._impulse_hist.clear()
        self._impulse_macd = 0.0
        self._impulse_ready = False
        self._prev_impulse = None
        self._prev_signal = None
        self._lows.clear()
        self._highs.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
