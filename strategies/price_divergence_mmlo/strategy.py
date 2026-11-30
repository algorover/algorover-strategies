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


STRATEGY_SLUG = "price-divergence-mmlo"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_window(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    return sum(window) / period


def top_fractal(series: list[float]) -> bool:
    if len(series) < 5:
        return False
    s = series[-5:]
    return s[4] < s[2] and s[3] < s[2] and s[2] > s[1] and s[2] > s[0]


def bot_fractal(series: list[float]) -> bool:
    if len(series) < 5:
        return False
    s = series[-5:]
    return s[4] > s[2] and s[3] > s[2] and s[2] < s[1] and s[2] < s[0]


class PriceDivergenceMmloConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    method: int = 1
    use_regular: bool = True
    use_hidden: bool = True
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_smooth: PositiveInt = 9
    mmlo_length: PositiveInt = 100
    mmlo_quad: PositiveInt = 2
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class PriceDivergenceMmlo(Strategy):
    """Price divergence entries confirmed by Murrey Math oscillator zones.

    FMZ index 3014 (Price-Divergence-Based-Trend-Trading-Strategy.md). Executable
    Pine defaults to MACD histogram divergence fractals with MMLO quadrant filter
    (quad=2). Long on bullish regular/hidden divergence when prior-bar MMLO zone
    confirms; close long when oscillator <= 0. Short symmetric with oscillator >= 0.
    Source backtest period 2h; bar_type 2-HOUR-LAST-EXTERNAL. Pine point-based
    strategy.exit trail is omitted (bar-only perpetual has no tick trail_points).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction`` that stood in for percent-of-equity). An entry against an open (or
    just-closed) position closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending (the port closed and opened in the same bar). The
    oscillator exits are kept; the source has no loss exit, so ``stop_loss_pct`` closes when
    a completed bar breaches that distance from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits latch
    until flat with nothing pending.
    """

    def __init__(self, config: PriceDivergenceMmloConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.method != 1:
            raise ValueError("Only MACD method (1) is implemented")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque()
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self._method_series: deque[float] = deque()
        self._fast_ma: float | None = None
        self._slow_ma: float | None = None
        self._macd_signal: float | None = None
        self._prev_oscillator: float | None = None
        self._high_prev_ind: float | None = None
        self._high_prev_price: float | None = None
        self._low_prev_ind: float | None = None
        self._low_prev_price: float | None = None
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._update(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        closing = False
        if signals["exit_long"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long, closing = False, True
        if signals["exit_short"] and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short, closing = False, True

        if signals["enter_long"] and not is_long:
            self._open_or_flip(OrderSide.BUY, close, opposite=is_short, closing=closing)
        elif signals["enter_short"] and not is_short:
            self._open_or_flip(OrderSide.SELL, close, opposite=is_long, closing=closing)

    def _open_or_flip(self, side: OrderSide, price: float, *, opposite: bool, closing: bool) -> None:
        if closing:
            # A close was just submitted: open only after it fills and nothing is pending.
            self._deferred_entry = (side, price)
        elif opposite:
            self._flip(side, price)
        else:
            self._enter(side, price)

    def _macd_hist(self, close: float) -> float | None:
        self._closes.append(close)
        fast = sma_window(self._closes, int(self.config.macd_fast))
        slow = sma_window(self._closes, int(self.config.macd_slow))
        if fast is None or slow is None:
            return None
        macd = fast - slow
        self._macd_signal = ema_next(self._macd_signal, macd, int(self.config.macd_smooth))
        return macd - self._macd_signal

    def _mmlo(self, high: float, low: float, close: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        n = int(self.config.mmlo_length)
        if len(self._highs) < n:
            return None
        hi = max(list(self._highs)[-n:])
        lo = min(list(self._lows)[-n:])
        rng = hi - lo
        if rng <= 0.0:
            return 0.0
        mult = 0.125
        midline = lo + (rng * mult) * 4.0
        return (close - midline) / (rng / 2.0)

    def _quad_long(self, oscillator: float) -> bool:
        mult = 0.125
        quad = int(self.config.mmlo_quad)
        if quad == 1:
            return oscillator > 0
        if quad == 2:
            return oscillator > 0 and oscillator > mult * 2
        if quad == 3:
            return oscillator > 0 and oscillator > mult * 4
        if quad == 4:
            return oscillator > 0 and oscillator > mult * 6
        return False

    def _quad_short(self, oscillator: float) -> bool:
        mult = 0.125
        quad = int(self.config.mmlo_quad)
        if quad == 1:
            return oscillator < 0
        if quad == 2:
            return oscillator < 0 and oscillator < -mult * 2
        if quad == 3:
            return oscillator < 0 and oscillator < -mult * 4
        if quad == 4:
            return oscillator < 0 and oscillator < -mult * 6
        return False

    def _update(self, bar: Bar) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        hist = self._macd_hist(close)
        if hist is None:
            return None
        self._method_series.append(hist)
        series = list(self._method_series)
        if len(series) < 5:
            return None

        oscillator = self._mmlo(high, low, close)
        if oscillator is None:
            return None

        fractal_top = top_fractal(series)
        fractal_bot = bot_fractal(series)
        ind_at_pivot = series[-3]
        high_at_pivot = list(self._highs)[-3] if len(self._highs) >= 3 else high
        low_at_pivot = list(self._lows)[-3] if len(self._lows) >= 3 else low

        regular_bearish = False
        hidden_bearish = False
        regular_bullish = False
        hidden_bullish = False

        if fractal_top and self._high_prev_ind is not None and self._high_prev_price is not None:
            regular_bearish = high_at_pivot > self._high_prev_price and ind_at_pivot < self._high_prev_ind
            hidden_bearish = high_at_pivot < self._high_prev_price and ind_at_pivot > self._high_prev_ind

        if fractal_bot and self._low_prev_ind is not None and self._low_prev_price is not None:
            regular_bullish = low_at_pivot < self._low_prev_price and ind_at_pivot > self._low_prev_ind
            hidden_bullish = low_at_pivot > self._low_prev_price and ind_at_pivot < self._low_prev_ind

        if fractal_top:
            self._high_prev_ind = ind_at_pivot
            self._high_prev_price = high_at_pivot
        if fractal_bot:
            self._low_prev_ind = ind_at_pivot
            self._low_prev_price = low_at_pivot

        prev_osc = self._prev_oscillator
        self._prev_oscillator = oscillator

        enter_long = False
        enter_short = False
        if prev_osc is not None:
            bull = (self.config.use_regular and regular_bullish) or (
                self.config.use_hidden and hidden_bullish
            )
            bear = (self.config.use_regular and regular_bearish) or (
                self.config.use_hidden and hidden_bearish
            )
            enter_long = bull and self._quad_long(prev_osc)
            enter_short = bear and self._quad_short(prev_osc)

        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
            "exit_long": oscillator <= 0,
            "exit_short": oscillator >= 0,
        }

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
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._method_series.clear()
        self._fast_ma = None
        self._slow_ma = None
        self._macd_signal = None
        self._prev_oscillator = None
        self._high_prev_ind = None
        self._high_prev_price = None
        self._low_prev_ind = None
        self._low_prev_price = None
        self._exit_pending = False
        self._deferred_entry = None
