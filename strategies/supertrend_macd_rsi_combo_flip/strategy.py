from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-macd-rsi-combo-flip"


class _PineSupertrend:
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
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return direction


def _linreg_slope(values: deque[float]) -> float | None:
    n = len(values)
    if n == 0:
        return None
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    denom = sum((x - x_mean) ** 2 for x in range(n))
    if denom == 0.0:
        return 0.0
    return sum((x - x_mean) * (y - y_mean) for x, y in enumerate(values)) / denom


def _integerize_signal(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._prev_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        gain = max(close - self._prev_close, 0.0)
        loss = max(self._prev_close - close, 0.0)
        self._prev_close = close
        if self._avg_gain is None:
            self._avg_gain = gain
            self._avg_loss = loss
            return None
        period = self.period
        self._avg_gain = (self._avg_gain * (period - 1) + gain) / period
        self._avg_loss = (self._avg_loss * (period - 1) + loss) / period
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class SupertrendMacdRsiComboFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 2.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    macd_slope_lookback_open: PositiveInt = 7
    macd_slope_lookback_close: PositiveInt = 3
    macd_slope_open_threshold: PositiveFloat = 0.75
    rsi_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendMacdRsiComboFlip(Strategy):
    """SuperTrend plus MACD slope and RSI combined open/close signals.

    FMZ index 5353 (超趋势MACD量化策略Supertrend-MACD-Quantitative-Strategy.md).
    ``st_signal`` on SuperTrend direction change; MACD slow slope threshold/trend
    for ``macd_signal``; RSI 80/20 close bias; open when ST and MACD agree and
    close when MACD slope sign or RSI close fires. Source ``period: 1d`` with
    daily MACD security → ``1-DAY-LAST-EXTERNAL``. Histogram crossover tracked
    but not wired into open/close in Pine.
    Review 2026-08-21: ``_WilderRsi`` returns Pine 0–100 scale (not Nautilus 0–1).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: SupertrendMacdRsiComboFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.supertrend_factor))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal_ema = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._macd_history: deque[float] = deque(
            maxlen=int(config.macd_slope_lookback_open),
        )
        self._macd_slope_history: deque[float] = deque(
            maxlen=int(config.macd_slope_lookback_close),
        )
        self._prev_direction: int | None = None
        self._st_signal = 0.0
        self._macd_open_signal = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        open_long, open_short, close_long, close_short = signals
        close = bar.close.as_double()

        if is_long and close_long:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and close_short:
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if open_long and not is_long:
            entry = (OrderSide.BUY, close)
        elif open_short and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        direction = self._supertrend.update(high, low, close)
        if direction is None or self._prev_direction is None:
            if direction is not None:
                self._prev_direction = direction
            return None

        dir_change = direction - self._prev_direction
        self._prev_direction = direction
        if dir_change < 0:
            self._st_signal = 4.0
        elif dir_change > 0:
            self._st_signal = -4.0

        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        macd_close_signal = 0
        rsi_close_signal = 0
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = self._macd_fast.value - self._macd_slow.value
            self._macd_signal_ema.update_raw(macd_line)
            self._macd_history.append(macd_line)
            macd_slow_slope = _linreg_slope(self._macd_history)
            if macd_slow_slope is not None:
                threshold = float(self.config.macd_slope_open_threshold)
                prev_slope = self._macd_slope_history[-1] if self._macd_slope_history else 0.0
                trend = macd_slow_slope - prev_slope
                if abs(macd_slow_slope) >= threshold and macd_slow_slope * trend > 0:
                    sign = 1.0 if macd_slow_slope > 0 else -1.0
                    self._macd_open_signal = 3.0 * sign
                else:
                    self._macd_open_signal = 0.0
                self._macd_slope_history.append(macd_slow_slope)
                macd_close_signal = _integerize_signal(
                    _linreg_slope(self._macd_slope_history) or 0.0,
                )

        rsi_val = self._rsi.update(close)
        if rsi_val is not None:
            if rsi_val > 80.0:
                rsi_close_signal = -1
            elif rsi_val < 20.0:
                rsi_close_signal = 1

        close_signal = 0
        close_parts = [macd_close_signal, rsi_close_signal]
        if 1 in close_parts:
            close_signal = 1
        elif -1 in close_parts:
            close_signal = -1
        close_signal *= 5

        open_signal = 0
        if self._macd_open_signal * self._st_signal > 0 and self._macd_open_signal * macd_close_signal >= 0:
            open_signal = _integerize_signal(self._st_signal) * 6

        if not trade:
            return None

        open_long = open_short = close_long = close_short = False
        if open_signal * close_signal >= 0:
            if open_signal > 0:
                open_long = True
            elif open_signal < 0:
                open_short = True
        if close_signal < 0:
            close_long = True
        if close_signal > 0:
            close_short = True
        return open_long, open_short, close_long, close_short

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        self._supertrend = _PineSupertrend(
            int(self.config.atr_period),
            float(self.config.supertrend_factor),
        )
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal_ema.reset()
        self._rsi = _WilderRsi(int(self.config.rsi_period))
        self._macd_history.clear()
        self._macd_slope_history.clear()
        self._prev_direction = None
        self._st_signal = 0.0
        self._macd_open_signal = 0.0
        self._exit_pending = False
        self._deferred_entry = None
