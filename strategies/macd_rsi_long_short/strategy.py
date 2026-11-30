from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-long-short"


PositionSide = Literal["LONG", "SHORT"]
ExitReason = Literal["STOP_LOSS", "TAKE_PROFIT", "TRAILING_STOP"]


def source_signal_active(
    macd: float,
    rsi: float,
    fast_ema: float,
    slow_ema: float,
    long_macd_threshold: float,
    long_rsi_threshold: float,
    short_macd_threshold: float,
    short_rsi_threshold: float,
) -> bool:
    """Return the Pine tradeDirection value before edge detection."""
    buy_condition = (
        macd < long_macd_threshold
        and rsi < long_rsi_threshold
        and fast_ema < slow_ema
    )
    sell_condition = (
        macd > short_macd_threshold
        and rsi > short_rsi_threshold
        and fast_ema > slow_ema
    )
    return buy_condition or sell_condition


def transition_side(previous_signal: bool, signal: bool) -> PositionSide | None:
    """Map the source Boolean edge logic to its submitted position side."""
    if not previous_signal and signal:
        return "LONG"
    if previous_signal and not signal:
        return "SHORT"
    return None


def risk_exit_reason(
    side: PositionSide,
    entry_price: float,
    bar_high: float,
    bar_low: float,
    tick_size: float,
    take_profit_ticks: float,
    stop_loss_ticks: float,
    trailing_stop_ticks: float,
    trailing_offset_ticks: float,
    favorable_extreme: float,
) -> tuple[ExitReason | None, float]:
    """Evaluate source tick-based exits and return the updated favorable extreme."""
    if side == "LONG":
        next_extreme = max(favorable_extreme, bar_high)
        if bar_low <= entry_price - stop_loss_ticks * tick_size:
            return "STOP_LOSS", next_extreme
        if bar_high >= entry_price + take_profit_ticks * tick_size:
            return "TAKE_PROFIT", next_extreme
        activation = entry_price + trailing_stop_ticks * tick_size
        trailing_price = next_extreme - trailing_offset_ticks * tick_size
        if next_extreme >= activation and bar_low <= trailing_price:
            return "TRAILING_STOP", next_extreme
        return None, next_extreme

    next_extreme = min(favorable_extreme, bar_low)
    if bar_high >= entry_price + stop_loss_ticks * tick_size:
        return "STOP_LOSS", next_extreme
    if bar_low <= entry_price - take_profit_ticks * tick_size:
        return "TAKE_PROFIT", next_extreme
    activation = entry_price - trailing_stop_ticks * tick_size
    trailing_price = next_extreme + trailing_offset_ticks * tick_size
    if next_extreme <= activation and bar_high >= trailing_price:
        return "TRAILING_STOP", next_extreme
    return None, next_extreme


class _RollingSma:
    """Maintain a fixed-window simple moving average for scalar values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        self.value = sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0


class _WilderRsi:
    """Compute RSI with Wilder smoothing as used by Pine RSI."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if not self.initialized:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
            self.initialized = True
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period

        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False


class _MacdRsi:
    """Compute both source indicators, including the unused MACD signal line."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        rsi_period: int,
    ) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = _RollingSma(signal_period)
        self.rsi = _WilderRsi(rsi_period)
        self.macd = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self.fast.initialized
            and self.slow.initialized
            and self.signal.initialized
            and self.rsi.initialized
        )

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        self.rsi.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.macd = self.fast.value - self.slow.value
        self.signal.update_raw(self.macd)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.rsi.reset()
        self.macd = 0.0


class MacdRsiLongShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD and RSI long-short strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 9
    rsi_period: PositiveInt = 14
    long_macd_threshold: float = -0.1
    long_rsi_threshold: PositiveFloat = 27.0
    short_macd_threshold: PositiveFloat = 0.125
    short_rsi_threshold: PositiveFloat = 81.0
    take_profit_ticks: PositiveFloat = 2500.0
    stop_loss_ticks: PositiveFloat = 600.0
    trailing_stop_ticks: PositiveFloat = 300.0
    trailing_offset_ticks: PositiveFloat = 50.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.5065e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.0078e-05


class MacdRsiLongShort(Strategy):
    """Migrate the bar-based trading behavior of FMZ strategy 428795.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1-unit quantity, doubled on reversal). An opposite edge closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending; a same-side edge
    never adds. The source tick stop, target and trailing stop are kept; after a restart
    without that state they are rebuilt from the actual average entry, and a net position
    without a strategy position record is closed. Risk exits latch until flat with
    nothing pending.
    """

    def __init__(self, config: MacdRsiLongShortConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast period must be less than the slow period")
        if config.long_macd_threshold >= config.short_macd_threshold:
            raise ValueError("The long MACD threshold must be below the short threshold")
        if config.long_rsi_threshold >= config.short_rsi_threshold:
            raise ValueError("The long RSI threshold must be below the short threshold")
        if config.stop_loss_ticks < 1.0:
            raise ValueError("stop_loss_ticks must be at least 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.indicator = _MacdRsi(
            config.fast_period,
            config.slow_period,
            config.signal_period,
            config.rsi_period,
        )
        self.previous_signal = False
        self.position_side: PositionSide | None = None
        self.entry_price: float | None = None
        self.favorable_extreme: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.indicator.update_raw(data.close.as_double())
            if self.indicator.initialized:
                self.previous_signal = self._signal_active()

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        ready, next_side = self._advance(bar)
        if not ready:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            in_position = False
        if self._has_pending():
            return
        if in_position and self._risk_exit_hit(bar, is_long=is_long):
            self._latch_exit(True)
            return
        if next_side == "LONG" and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, bar.close.as_double())
            else:
                self._open(OrderSide.BUY, bar.close.as_double())
        elif next_side == "SHORT" and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, bar.close.as_double())
            else:
                self._open(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, PositionSide | None]:
        self.indicator.update_raw(bar.close.as_double())
        if not self.indicator.initialized:
            return False, None
        signal = self._signal_active()
        next_side = transition_side(self.previous_signal, signal)
        self.previous_signal = signal
        return True, next_side

    def _signal_active(self) -> bool:
        return source_signal_active(
            self.indicator.macd,
            self.indicator.rsi.value,
            self.indicator.fast.value,
            self.indicator.slow.value,
            self.config.long_macd_threshold,
            self.config.long_rsi_threshold,
            self.config.short_macd_threshold,
            self.config.short_rsi_threshold,
        )

    def _risk_exit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        side: PositionSide = "LONG" if is_long else "SHORT"
        if (
            self.position_side != side
            or self.entry_price is None
            or self.favorable_extreme is None
        ):
            # Restart without source exit state: rebuild it from the actual average entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_risk_state(side, entry)
        assert self.entry_price is not None and self.favorable_extreme is not None
        reason, next_extreme = risk_exit_reason(
            side,
            self.entry_price,
            bar.high.as_double(),
            bar.low.as_double(),
            self.instrument.price_increment.as_double(),
            self.config.take_profit_ticks,
            self.config.stop_loss_ticks,
            self.config.trailing_stop_ticks,
            self.config.trailing_offset_ticks,
            self.favorable_extreme,
        )
        self.favorable_extreme = next_extreme
        if reason is None:
            return False
        self._clear_risk_state()
        return True

    def _set_risk_state(self, side: PositionSide, entry: float) -> None:
        self.position_side = side
        self.entry_price = entry
        self.favorable_extreme = entry

    def _clear_risk_state(self) -> None:
        self.position_side = None
        self.entry_price = None
        self.favorable_extreme = None

    def _open(self, side: OrderSide, reference_price: float) -> None:
        if self._enter(side, reference_price):
            self._set_risk_state("LONG" if side == OrderSide.BUY else "SHORT", reference_price)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_risk_state()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self.previous_signal = False
        self._clear_risk_state()
        self._exit_pending = False
        self._deferred_entry = None
