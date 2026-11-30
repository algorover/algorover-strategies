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


STRATEGY_SLUG = "zigzag-stochastic-reversal"


_ATR_PERIODS = {
    "ATR005 * X": 5,
    "ATR010 * X": 10,
    "ATR020 * X": 20,
    "ATR050 * X": 50,
    "ATR100 * X": 100,
    "ATR250 * X": 250,
}


class _RollingSma:
    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return None
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value


class _WilderAtr:
    """Calculate Pine-compatible ATR with an SMA seed and Wilder updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        previous_close = self._previous_close
        self._previous_close = close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + true_range) / self.period
        return self.value


class ZigzagStochasticReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    percent_method: str = "MANUAL"
    manual_reversal_percent: float = 0.25
    percent_multiplier: PositiveFloat = 1.0
    stochastic_k_length: PositiveInt = 9
    stochastic_k_smoothing: PositiveInt = 3
    stop_loss_ticks: PositiveInt = 100
    take_profit_ticks: PositiveInt = 300
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00090078


class ZigzagStochasticReversal(Strategy):
    """Trade ZigZag reversals confirmed by a smoothed stochastic oscillator.

    The implementation preserves FMZ strategy 483102 bar-close signals. A long
    signal requires close above the current reversal line and stochastic K below
    30; a short signal uses the inverse line test and K above 70. Protective
    prices are refreshed on every qualifying signal, matching repeated Pine
    ``strategy.exit`` calls even when pyramiding suppresses a same-side entry.

    V3: the source fixed quantity is replaced by ``initial_capital x leverage x
    order_fraction`` under the Runtime current-equity exposure cap. A reversal
    closes reduce-only first and opens the new side only once actually flat with
    no pending orders. Bracket hits latch reduce-only closes until flat; a
    position without bracket state (restart) gets its brackets rebuilt from the
    actual average fill, or is closed when no strategy position record exists.
    """

    def __init__(self, config: ZigzagStochasticReversalConfig) -> None:
        super().__init__(config)
        if config.percent_method != "MANUAL" and config.percent_method not in _ATR_PERIODS:
            raise ValueError(f"Unsupported percent_method: {config.percent_method}")
        if not 0.0 <= config.manual_reversal_percent <= 99.0:
            raise ValueError("manual_reversal_percent must be between 0 and 99")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if int(config.stop_loss_ticks) < 1 or int(config.take_profit_ticks) < 1:
            raise ValueError("stop_loss_ticks and take_profit_ticks must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = int(config.stochastic_k_length) + int(config.stochastic_k_smoothing) + 2
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._raw_k_sma = _RollingSma(int(config.stochastic_k_smoothing))
        atr_period = _ATR_PERIODS.get(config.percent_method)
        self._atr = _WilderAtr(atr_period) if atr_period is not None else None
        self._direction_up: bool | None = None
        self._high_track: float | None = None
        self._low_track: float | None = None
        self._pivot: float | None = None
        self._reverse_line: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._bar_count = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, int, float, float, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        signals = self._advance(bar, trade=True)
        exit_now = in_position and self._brackets_hit(high, low, is_long)
        if exit_now or self._exit_pending:
            if self._latch_exit(in_position) or exit_now:
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return
        long_entry, short_entry = signals
        close = bar.close.as_double()
        tick_size = self.instrument.price_increment.as_double()
        stop_distance = int(self.config.stop_loss_ticks) * tick_size
        take_profit_distance = int(self.config.take_profit_ticks) * tick_size

        if long_entry:
            stop, take_profit = close - stop_distance, close + take_profit_distance
            if is_long:
                self._set_brackets(1, stop, take_profit)
            elif is_short:
                self._reverse(OrderSide.BUY, 1, stop, take_profit, close)
            else:
                self._open(OrderSide.BUY, 1, stop, take_profit, close)
        elif short_entry:
            stop, take_profit = close + stop_distance, close - take_profit_distance
            if is_short:
                self._set_brackets(-1, stop, take_profit)
            elif is_long:
                self._reverse(OrderSide.SELL, -1, stop, take_profit, close)
            else:
                self._open(OrderSide.SELL, -1, stop, take_profit, close)

    def _reverse(self, side: OrderSide, sign: int, stop: float, take_profit: float, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_brackets()
        self._deferred_entry = (side, sign, stop, take_profit, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, sign, stop, take_profit, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._open(side, sign, stop, take_profit, price)

    def _open(self, side: OrderSide, sign: int, stop: float, take_profit: float, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._set_brackets(sign, stop, take_profit)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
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
        self._clear_brackets()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr = self._atr.update(high, low, close) if self._atr is not None else None
        percent = self._reversal_fraction(open_price, atr)
        self._update_zigzag(high, low, close, percent)

        self._highs.append(high)
        self._lows.append(low)
        raw_k = self._stochastic_k(close)
        stochastic_k = self._raw_k_sma.update(raw_k)
        if not trade or self._reverse_line is None or stochastic_k is None:
            return None
        return close > self._reverse_line and stochastic_k < 30.0, close < self._reverse_line and stochastic_k > 70.0

    def _reversal_fraction(self, open_price: float, atr: float | None) -> float | None:
        if self.config.percent_method == "MANUAL":
            return self.config.manual_reversal_percent / 100.0
        if atr is None or open_price == 0.0:
            return None
        return atr / open_price * float(self.config.percent_multiplier)

    def _update_zigzag(self, high: float, low: float, close: float, percent: float | None) -> None:
        previous_high = self._previous_high
        previous_low = self._previous_low
        self._previous_high = high
        self._previous_low = low
        self._bar_count += 1
        if self._bar_count < 2 or percent is None:
            return
        if self._direction_up is None:
            self._direction_up = True
        reverse_range = (self._pivot or 0.0) * percent

        # Pine evaluates the downward branch after an upward reversal on the same bar.
        if self._direction_up:
            self._low_track = None
            if self._high_track is None:
                assert previous_high is not None
                self._high_track = high if high > previous_high else previous_high
            elif high > self._high_track:
                self._high_track = high
            self._reverse_line = self._high_track - reverse_range
            if close <= self._reverse_line:
                self._pivot = self._high_track
                self._direction_up = False

        if not self._direction_up:
            self._high_track = None
            if self._low_track is None:
                assert previous_low is not None
                self._low_track = low if low < previous_low else previous_low
            elif low < self._low_track:
                self._low_track = low
            self._reverse_line = self._low_track + reverse_range
            if close >= self._reverse_line:
                self._pivot = self._low_track
                self._direction_up = True

    def _stochastic_k(self, close: float) -> float | None:
        length = int(self.config.stochastic_k_length)
        if len(self._highs) < length or len(self._lows) < length:
            return None
        highest = max(list(self._highs)[-length:])
        lowest = min(list(self._lows)[-length:])
        if highest == lowest:
            return None
        return 100.0 * (close - lowest) / (highest - lowest)

    def _set_brackets(self, side: int, stop: float, take_profit: float) -> None:
        self._bracket_side = side
        self._stop_price = stop
        self._take_profit_price = take_profit

    def _brackets_hit(self, high: float, low: float, is_long: bool) -> bool:
        side = 1 if is_long else -1
        if self._bracket_side != side and not self._rebuild_brackets(side):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _rebuild_brackets(self, side: int) -> bool:
        """Rebuild missing bracket state (e.g. after a restart) from the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        tick_size = self.instrument.price_increment.as_double()
        self._set_brackets(
            side,
            entry - side * int(self.config.stop_loss_ticks) * tick_size,
            entry + side * int(self.config.take_profit_ticks) * tick_size,
        )
        return True

    def _clear_brackets(self) -> None:
        self._bracket_side = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
