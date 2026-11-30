from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "reversal-catcher"


@dataclass(frozen=True)
class PriceBar:
    """Minimal completed-bar values used by the portable signal calculation."""

    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class EntrySignal:
    """Entry direction and the source strategy's persistent exit levels."""

    direction: str
    stop: float
    target: float


def _ema(values: list[float], length: int) -> list[float]:
    """Return the Pine-compatible exponentially weighted series."""
    alpha = 2.0 / (length + 1.0)
    output = [values[0]]
    for value in values[1:]:
        output.append(alpha * value + (1.0 - alpha) * output[-1])
    return output


def _rsi(values: list[float], length: int) -> list[float | None]:
    """Return Wilder RSI values with an SMA seed and Wilder smoothing."""
    output: list[float | None] = [None] * len(values)
    if len(values) <= length:
        return output

    gains: list[float] = []
    losses: list[float] = []
    for index in range(1, len(values)):
        change = values[index] - values[index - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    average_gain = sum(gains[:length]) / length
    average_loss = sum(losses[:length]) / length
    output[length] = _rsi_value(average_gain, average_loss)
    for index in range(length + 1, len(values)):
        average_gain = (average_gain * (length - 1) + gains[index - 1]) / length
        average_loss = (average_loss * (length - 1) + losses[index - 1]) / length
        output[index] = _rsi_value(average_gain, average_loss)
    return output


def _rsi_value(average_gain: float, average_loss: float) -> float | None:
    if average_gain == 0.0 and average_loss == 0.0:
        return None
    if average_loss == 0.0:
        return 100.0
    if average_gain == 0.0:
        return 0.0
    relative_strength = average_gain / average_loss
    return 100.0 - 100.0 / (1.0 + relative_strength)


def _bollinger(values: list[float], length: int, multiplier: float) -> tuple[float, float, float]:
    """Return basis, upper, and lower bands using population deviation."""
    window = values[-length:]
    basis = sum(window) / length
    variance = sum((value - basis) ** 2 for value in window) / length
    deviation = sqrt(variance) * multiplier
    return basis, basis + deviation, basis - deviation


def evaluate_entry(
    *,
    previous: PriceBar,
    current: PriceBar,
    previous_upper: float,
    previous_lower: float,
    current_basis: float,
    current_upper: float,
    current_lower: float,
    previous_rsi: float,
    current_rsi: float,
    fast_ema: float,
    slow_ema: float,
    overbought: float,
    oversold: float,
) -> EntrySignal | None:
    """Evaluate the confirmed-bar entry rules without changing their direction."""
    higher_high_low = (
        current.low > previous.low
        and current.high > previous.high
        and current.close > previous.high
    )
    lower_high_low = (
        current.low < previous.low
        and current.high < previous.high
        and current.close < previous.low
    )
    long_condition = (
        previous.high < previous_lower
        and current.close > current_lower
        and current.close < current_upper
        and higher_high_low
        and previous_rsi <= oversold < current_rsi
        and fast_ema < slow_ema
    )
    if long_condition:
        target = current_upper if current.high >= current_basis else current_basis
        return EntrySignal("LONG", previous.low, target)

    short_condition = (
        previous.low > previous_upper
        and current.close < current_upper
        and current.close > current_lower
        and lower_high_low
        and previous_rsi >= overbought > current_rsi
        and fast_ema > slow_ema
    )
    if short_condition:
        target = current_lower if current.low <= current_basis else current_basis
        return EntrySignal("SHORT", previous.high, target)
    return None


def calculate_entry(bars: list[PriceBar], config: ReversalCatcherConfig) -> EntrySignal | None:
    """Calculate the latest entry from completed source bars."""
    required = max(config.bb_length + 1, config.rsi_length + 2, 2)
    if len(bars) < required:
        return None
    closes = [bar.close for bar in bars]
    current_basis, current_upper, current_lower = _bollinger(
        closes,
        config.bb_length,
        float(config.bb_multiplier),
    )
    _, previous_upper, previous_lower = _bollinger(
        closes[:-1],
        config.bb_length,
        float(config.bb_multiplier),
    )
    rsi_values = _rsi(closes, config.rsi_length)
    previous_rsi = rsi_values[-2]
    current_rsi = rsi_values[-1]
    if previous_rsi is None or current_rsi is None:
        return None
    fast_ema = _ema(closes, config.fast_ema_length)[-1]
    slow_ema = _ema(closes, config.slow_ema_length)[-1]
    return evaluate_entry(
        previous=bars[-2],
        current=bars[-1],
        previous_upper=previous_upper,
        previous_lower=previous_lower,
        current_basis=current_basis,
        current_upper=current_upper,
        current_lower=current_lower,
        previous_rsi=previous_rsi,
        current_rsi=current_rsi,
        fast_ema=fast_ema,
        slow_ema=slow_ema,
        overbought=float(config.overbought),
        oversold=float(config.oversold),
    )


def exit_triggered(*, direction: str, close: float, stop: float, target: float) -> bool:
    """Return whether a completed close reaches the persistent stop or target."""
    if direction == "LONG":
        return close >= target or close <= stop
    if direction == "SHORT":
        return close <= target or close >= stop
    return False


class ReversalCatcherConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the Bollinger, RSI, and EMA reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 1.5
    fast_ema_length: PositiveInt = 21
    slow_ema_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    overbought: PositiveFloat = 70.0
    oversold: PositiveFloat = 30.0
    trade_type: str = "Both"
    end_of_day: PositiveInt = 1500
    market_always_on: bool = False
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class ReversalCatcher(Strategy):
    """Capture confirmed reversals against the current EMA trend.

    The strategy reproduces the source's close-based Bollinger re-entry and
    RSI crossing rules. Entry-time stop and target prices persist until a
    later completed bar reaches one of them or the daily cutoff flattens the
    position.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The fixed 1 BTC ``order_quantity`` is replaced
      by the shared capital-fraction decision against the Runtime exposure snapshot
      (``order_fraction`` 0.639246 = 1 BTC x 63924.6 median close / 100000). Reversals
      no longer submit one order sized as the new position plus the open quantity:
      they close reduce-only first and open only after ``on_position_closed`` proves
      the account flat. The persistent entry-bar stop/target exit cancels open orders
      and closes reduce-only through a latch until flat with nothing pending; a
      position without recorded levels (restart) is closed through the same latch.
    """

    def __init__(self, config: ReversalCatcherConfig) -> None:
        super().__init__(config)
        self.signal_bar_type = config.bar_type
        self._validate_config()
        self.instrument: Instrument | None = None
        self._bars: list[PriceBar] = []
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: OrderSide | None = None

    def _validate_config(self) -> None:
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.order_fraction > 1.0 or self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 1.0 <= float(self.config.bb_multiplier) <= 4.0:
            raise ValueError("bb_multiplier must be between 1 and 4")
        if self.config.fast_ema_length < 5:
            raise ValueError("fast_ema_length must be at least 5")
        if self.config.slow_ema_length < 8:
            raise ValueError("slow_ema_length must be at least 8")
        if not 0.0 < float(self.config.oversold) < float(self.config.overbought) < 100.0:
            raise ValueError("RSI limits must satisfy 0 < oversold < overbought < 100")
        hours, minutes = divmod(self.config.end_of_day, 100)
        if hours > 23 or minutes > 59:
            raise ValueError("end_of_day must be a valid HHMM value")
        if self.config.trade_type not in {"Both", "TrendFollowing", "Reversal"}:
            raise ValueError("trade_type is not a source-supported value")
        required_bars = max(
            self.config.bb_length + 1,
            self.config.rsi_length + 2,
            self.config.fast_ema_length,
            self.config.slow_ema_length,
        )
        required = self.signal_bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._append_bar(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self._is_long()
        is_short = self._is_short()
        in_position = is_long or is_short
        if self._exit_pending or (in_position and not self._levels_recorded()):
            # Restart without recorded entry levels: exit rather than hold unprotected.
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not self.config.market_always_on and self._after_daily_cutoff(bar):
            self.cancel_all_orders(self.config.instrument_id)
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_levels()
            return
        if self._has_pending_orders():
            return

        signal = calculate_entry(self._bars, self.config)
        if signal is not None:
            self._stop_price = signal.stop
            self._target_price = signal.target
            if (signal.direction == "LONG" and not is_long) or (
                signal.direction == "SHORT" and not is_short
            ):
                self._submit_entry(signal.direction, reversing=is_long or is_short)
                return

        if self._levels_recorded() and (is_long or is_short):
            direction = "LONG" if is_long else "SHORT"
            if exit_triggered(
                direction=direction,
                close=bar.close.as_double(),
                stop=self._stop_price,
                target=self._target_price,
            ):
                self._latch_exit(True)
                self._clear_exit_levels()

    def _levels_recorded(self) -> bool:
        return self._stop_price is not None and self._target_price is not None

    def _append_bar(self, bar: Bar) -> None:
        self._bars.append(
            PriceBar(
                open=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
            ),
        )

    def _after_daily_cutoff(self, bar: Bar) -> bool:
        bar_open_ns = int(bar.ts_event) - int(self.signal_bar_type.spec.timedelta.total_seconds() * 1e9)
        opened_at = datetime.fromtimestamp(bar_open_ns / 1e9, tz=timezone.utc)
        hour_value = opened_at.hour * 100 + opened_at.minute
        return hour_value >= self.config.end_of_day

    def _is_long(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _is_short(self) -> bool:
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: str, *, reversing: bool) -> None:
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        if reversing:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, self._bars[-1].close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, self._bars[-1].close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        self._clear_exit_levels()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _clear_exit_levels(self) -> None:
        self._stop_price = None
        self._target_price = None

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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._bars.clear()
        self._clear_exit_levels()
        self._exit_pending = False
        self._deferred_entry = None
