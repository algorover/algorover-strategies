from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "simple-1m-scalper-by-thimblemunch"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class _PineEma:
    """Calculate a Pine-compatible EMA using an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value += alpha * (value - self.value)
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class StcCalculator:
    """Implement the source's double-stochastic STC calculation."""

    def __init__(self, length: int, fast_length: int, slow_length: int) -> None:
        self.length = length
        self.fast = _PineEma(fast_length)
        self.slow = _PineEma(slow_length)
        self._macd_window: deque[float] = deque(maxlen=length)
        self._smooth_window: deque[float] = deque(maxlen=length)
        self._first_stochastic = 0.0
        self._first_smooth: float | None = None
        self._second_stochastic = 0.0
        self._stc: float | None = None

    def update(self, close: float) -> float | None:
        fast = self.fast.update(close)
        slow = self.slow.update(close)
        if fast is None or slow is None:
            return None

        macd = fast - slow
        self._macd_window.append(macd)
        macd_low = min(self._macd_window)
        macd_spread = max(self._macd_window) - macd_low
        if macd_spread > 0.0:
            self._first_stochastic = (macd - macd_low) / macd_spread * 100.0

        if self._first_smooth is None:
            self._first_smooth = self._first_stochastic
        else:
            self._first_smooth += 0.5 * (
                self._first_stochastic - self._first_smooth
            )
        self._smooth_window.append(self._first_smooth)

        smooth_low = min(self._smooth_window)
        smooth_spread = max(self._smooth_window) - smooth_low
        if smooth_spread > 0.0:
            self._second_stochastic = (
                (self._first_smooth - smooth_low) / smooth_spread * 100.0
            )

        if self._stc is None:
            self._stc = self._second_stochastic
        else:
            self._stc += 0.5 * (self._second_stochastic - self._stc)
        return self._stc

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self._macd_window.clear()
        self._smooth_window.clear()
        self._first_stochastic = 0.0
        self._first_smooth = None
        self._second_stochastic = 0.0
        self._stc = None


def update_trend_state(
    *,
    close: float,
    high_limit: float | None,
    low_limit: float | None,
    previous_ret: float | None,
    previous_position: int,
) -> tuple[float | None, int]:
    """Return the recursive Trend Trader line and position state."""
    if high_limit is None or low_limit is None:
        return previous_ret, previous_position
    if close > high_limit and close > low_limit:
        ret = high_limit
    elif close < low_limit and close < high_limit:
        ret = low_limit
    else:
        ret = close if previous_ret is None else previous_ret

    if close > ret:
        position = 1
    elif close < ret:
        position = -1
    else:
        position = previous_position
    return ret, position


def signal_direction(
    *,
    close: float,
    ema_value: float | None,
    trend_position: int,
    stc_value: float | None,
    previous_stc: float | None,
    trend_ret: float | None,
    previous_close: float | None,
    previous_trend_ret: float | None,
) -> int:
    """Return the source entry direction as ``1``, ``-1``, or ``0``."""
    if (
        ema_value is None
        or stc_value is None
        or previous_stc is None
        or trend_ret is None
        or previous_close is None
        or previous_trend_ret is None
    ):
        return 0

    crossed_up = close > trend_ret and previous_close <= previous_trend_ret
    crossed_down = trend_ret > close and previous_trend_ret <= previous_close
    if close > ema_value and trend_position == 1 and stc_value > previous_stc:
        return 1 if crossed_up else 0
    if close < ema_value and trend_position == -1 and stc_value < previous_stc:
        return -1 if crossed_down else 0
    return 0


class SimpleOneMinuteScalperStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 380007."""

    instrument_id: InstrumentId
    bar_type: BarType
    stc_length: PositiveInt = 12
    fast_length: PositiveInt = 26
    slow_length: PositiveInt = 50
    trend_length: PositiveInt = 21
    trend_multiplier: PositiveFloat = 3.0
    ema_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.006113
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0076


class SimpleOneMinuteScalperStrategy(Strategy):
    """Trade Trend Trader crosses filtered by STC direction and EMA 200.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size`` (1 HYPE mapped to ``order_fraction`` at the benchmark-window
    median close); reversals close reduce-only first and open only once flat
    instead of one order of entry plus position size; an added ``stop_loss_pct``
    from the average fill latches reduce-only closes.
    """

    def __init__(self, config: SimpleOneMinuteScalperStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.stc = StcCalculator(
            int(config.stc_length),
            int(config.fast_length),
            int(config.slow_length),
        )
        self.ema = _PineEma(int(config.ema_period))
        self._true_ranges: deque[float] = deque(maxlen=int(config.trend_length))
        self._highs: deque[float] = deque(maxlen=int(config.trend_length))
        self._lows: deque[float] = deque(maxlen=int(config.trend_length))
        self._previous_close: float | None = None
        self._previous_stc: float | None = None
        self._trend_ret: float | None = None
        self._trend_position = 0
        self._previous_avg_tr: float | None = None
        self._previous_highest: float | None = None
        self._previous_lowest: float | None = None
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._update_state(bar)
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if direction != 0 and direction != side and not self._has_pending():
            self._reverse_to(direction, side, close)

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _update_state(self, bar: Bar) -> int:
        """Update indicators and return the entry direction for this bar."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        stc_value = self.stc.update(close)
        ema_value = self.ema.update(close)

        high_limit = None
        low_limit = None
        if (
            self._previous_highest is not None
            and self._previous_lowest is not None
            and self._previous_avg_tr is not None
        ):
            offset = self._previous_avg_tr * float(self.config.trend_multiplier)
            high_limit = self._previous_highest - offset
            low_limit = self._previous_lowest + offset

        previous_trend_ret = self._trend_ret
        self._trend_ret, self._trend_position = update_trend_state(
            close=close,
            high_limit=high_limit,
            low_limit=low_limit,
            previous_ret=self._trend_ret,
            previous_position=self._trend_position,
        )
        direction = signal_direction(
            close=close,
            ema_value=ema_value,
            trend_position=self._trend_position,
            stc_value=stc_value,
            previous_stc=self._previous_stc,
            trend_ret=self._trend_ret,
            previous_close=self._previous_close,
            previous_trend_ret=previous_trend_ret,
        )

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._true_ranges.append(true_range)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._true_ranges) == int(self.config.trend_length):
            denominator = len(self._true_ranges) * (len(self._true_ranges) + 1) / 2
            self._previous_avg_tr = sum(
                weight * value
                for weight, value in enumerate(self._true_ranges, start=1)
            ) / denominator
            self._previous_highest = max(self._highs)
            self._previous_lowest = min(self._lows)

        self._previous_close = close
        self._previous_stc = stc_value
        return direction

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _stop_hit(self, bar: Bar, side: int) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_breached(
            side=side, average_entry=average_entry, high=bar.high.as_double(),
            low=bar.low.as_double(), stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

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


    def on_stop(self) -> None:
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.stc.reset()
        self.ema.reset()
        self._true_ranges.clear()
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._previous_stc = None
        self._trend_ret = None
        self._trend_position = 0
        self._previous_avg_tr = None
        self._previous_highest = None
        self._previous_lowest = None
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
