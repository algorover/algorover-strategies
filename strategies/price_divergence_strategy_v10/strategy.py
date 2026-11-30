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


STRATEGY_SLUG = "price-divergence-strategy-v10"


def ema_next(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-compatible recursive EMA value."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def sma_window(values: deque[float], period: int) -> float | None:
    """Return the latest simple average, or None during warm-up."""
    if len(values) < period:
        return None
    window = list(values)[-period:]
    return sum(window) / period


def top_fractal(series: list[float]) -> bool:
    """Detect the five-bar top fractal confirmed on the current bar."""
    if len(series) < 5:
        return False
    values = series[-5:]
    return (
        values[4] < values[2]
        and values[3] < values[2]
        and values[2] > values[1]
        and values[2] > values[0]
    )


def bottom_fractal(series: list[float]) -> bool:
    """Detect the five-bar bottom fractal confirmed on the current bar."""
    if len(series) < 5:
        return False
    values = series[-5:]
    return (
        values[4] > values[2]
        and values[3] > values[2]
        and values[2] < values[1]
        and values[2] < values[0]
    )


class PriceDivergenceStrategyV10Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    method: int = 1
    use_hidden: bool = True
    use_regular: bool = True
    rsi_smooth: PositiveInt = 5
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_smooth: PositiveInt = 9
    mmlo_length: PositiveInt = 100
    mmlo_quad: PositiveInt = 2
    take_profit_points: float = 0.0
    stop_loss_points: float = 0.0
    trailing_stop_points: float = 100.0
    trailing_stop_offset_points: float = 0.0
    warmup_days: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class PriceDivergenceStrategyV10(Strategy):
    """Trade MACD price divergence confirmed by the Murrey Math oscillator.

    The source confirms five-bar divergence fractals two bars after their pivot.
    Bullish divergence enters long only when the prior MMLO value is in the
    configured positive quadrant; bearish divergence applies symmetrically.
    Positions close when MMLO reaches the opposite half of its range.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An entry against an open (or just-closed) position closes
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending (the port closed and opened in the same bar). The MMLO midpoint exits and source
    point exits are kept (the preset disables the point exits), so ``stop_loss_pct`` closes
    when a completed bar breaches that distance from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits latch
    until flat with nothing pending; stop cancels orders and closes reduce-only.
    """

    def __init__(self, config: PriceDivergenceStrategyV10Config) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.method != 1:
            raise ValueError("Only the source-default MACD method is supported")
        if not 1 <= config.mmlo_quad <= 4:
            raise ValueError("mmlo_quad must be between 1 and 4")
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        for value in (
            config.take_profit_points,
            config.stop_loss_points,
            config.trailing_stop_points,
            config.trailing_stop_offset_points,
        ):
            if value < 0:
                raise ValueError("Risk-management point values cannot be negative")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque()
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self._method_series: deque[float] = deque()
        self._macd_signal: float | None = None
        self._previous_oscillator: float | None = None
        self._previous_high_indicator: float | None = None
        self._previous_high_price: float | None = None
        self._previous_low_indicator: float | None = None
        self._previous_low_price: float | None = None
        self._entry_price: float | None = None
        self._trailing_extreme: float | None = None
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
        risk_exit = self._risk_exit(bar, is_long, is_short)
        closing = False
        if (signals["exit_long"] or risk_exit) and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_risk_state()
            is_long, closing = False, True
        if (signals["exit_short"] or risk_exit) and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_risk_state()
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

    def _macd_histogram(self, close: float) -> float | None:
        self._closes.append(close)
        fast = sma_window(self._closes, int(self.config.macd_fast))
        slow = sma_window(self._closes, int(self.config.macd_slow))
        if fast is None or slow is None:
            return None
        macd = fast - slow
        self._macd_signal = ema_next(
            self._macd_signal,
            macd,
            int(self.config.macd_smooth),
        )
        return macd - self._macd_signal

    def _mmlo(self, high: float, low: float, close: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        length = int(self.config.mmlo_length)
        if len(self._highs) < length:
            return None
        highest = max(list(self._highs)[-length:])
        lowest = min(list(self._lows)[-length:])
        price_range = highest - lowest
        if price_range <= 0.0:
            return 0.0
        midline = lowest + price_range * 0.5
        return (close - midline) / (price_range / 2.0)

    def _quadrant_allows(self, oscillator: float, long_side: bool) -> bool:
        threshold = 0.125 * 2 * (int(self.config.mmlo_quad) - 1)
        return oscillator > threshold if long_side else oscillator < -threshold

    def _update(self, bar: Bar) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        histogram = self._macd_histogram(close)
        if histogram is None:
            return None

        self._method_series.append(histogram)
        series = list(self._method_series)
        if len(series) < 5:
            return None
        oscillator = self._mmlo(high, low, close)
        if oscillator is None:
            return None

        fractal_top = top_fractal(series)
        fractal_bottom = bottom_fractal(series)
        indicator_at_pivot = series[-3]
        high_at_pivot = list(self._highs)[-3]
        low_at_pivot = list(self._lows)[-3]

        regular_bearish = False
        hidden_bearish = False
        regular_bullish = False
        hidden_bullish = False
        if (
            fractal_top
            and self._previous_high_indicator is not None
            and self._previous_high_price is not None
        ):
            regular_bearish = (
                high_at_pivot > self._previous_high_price
                and indicator_at_pivot < self._previous_high_indicator
            )
            hidden_bearish = (
                high_at_pivot < self._previous_high_price
                and indicator_at_pivot > self._previous_high_indicator
            )
        if (
            fractal_bottom
            and self._previous_low_indicator is not None
            and self._previous_low_price is not None
        ):
            regular_bullish = (
                low_at_pivot < self._previous_low_price
                and indicator_at_pivot > self._previous_low_indicator
            )
            hidden_bullish = (
                low_at_pivot > self._previous_low_price
                and indicator_at_pivot < self._previous_low_indicator
            )

        if fractal_top:
            self._previous_high_indicator = indicator_at_pivot
            self._previous_high_price = high_at_pivot
        if fractal_bottom:
            self._previous_low_indicator = indicator_at_pivot
            self._previous_low_price = low_at_pivot

        previous = self._previous_oscillator
        self._previous_oscillator = oscillator
        bullish = (self.config.use_regular and regular_bullish) or (
            self.config.use_hidden and hidden_bullish
        )
        bearish = (self.config.use_regular and regular_bearish) or (
            self.config.use_hidden and hidden_bearish
        )
        return {
            "enter_long": previous is not None and bullish and self._quadrant_allows(previous, True),
            "enter_short": previous is not None and bearish and self._quadrant_allows(previous, False),
            "exit_long": oscillator <= 0.0,
            "exit_short": oscillator >= 0.0,
        }

    def _risk_exit(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        """Evaluate source point exits from completed-bar high and low values."""
        if self._entry_price is None or (not is_long and not is_short):
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        take_profit = float(self.config.take_profit_points)
        stop_loss = float(self.config.stop_loss_points)
        if is_long:
            if take_profit >= 1.0 and high >= self._entry_price + take_profit:
                return True
            if stop_loss >= 1.0 and low <= self._entry_price - stop_loss:
                return True
        else:
            if take_profit >= 1.0 and low <= self._entry_price - take_profit:
                return True
            if stop_loss >= 1.0 and high >= self._entry_price + stop_loss:
                return True

        activation = float(self.config.trailing_stop_points)
        offset = float(self.config.trailing_stop_offset_points)
        if activation < 1.0 or offset < 1.0:
            return False
        if self._trailing_extreme is None:
            if is_long and high >= self._entry_price + activation:
                self._trailing_extreme = high
            elif is_short and low <= self._entry_price - activation:
                self._trailing_extreme = low
            return False
        if is_long:
            self._trailing_extreme = max(self._trailing_extreme, high)
            return low <= self._trailing_extreme - offset
        self._trailing_extreme = min(self._trailing_extreme, low)
        return high >= self._trailing_extreme + offset

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self._entry_price = price
        self._trailing_extreme = None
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
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_risk_state()
        if self._deferred_entry is None:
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

    def _quantity(self, price: float):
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

    def _reset_risk_state(self) -> None:
        self._entry_price = None
        self._trailing_extreme = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._reset_risk_state()
        self._exit_pending = False
        self._deferred_entry = None
