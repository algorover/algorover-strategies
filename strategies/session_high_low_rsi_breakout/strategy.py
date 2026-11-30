from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderRsi:
    """Calculate RSI with Wilder's moving-average initialization and update."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.reset()

    def update(self, close: float) -> float | None:
        """Consume one close and return RSI once the initial window is ready."""
        if close <= 0.0:
            raise ValueError("close must be positive")
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._initial_gains.append(gain)
            self._initial_losses.append(loss)
            if len(self._initial_gains) < self.period:
                return None
            self._average_gain = sum(self._initial_gains) / self.period
            self._average_loss = sum(self._initial_losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period

        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        """Clear all accumulated closes and Wilder averages."""
        self._previous_close: float | None = None
        self._initial_gains: list[float] = []
        self._initial_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None


def update_session_levels(
    *,
    hour: int,
    minute: int,
    high: float,
    low: float,
    session_start_hour: int,
    session_start_minute: int,
    session_end_minute: int,
    session_high: float | None,
    session_low: float | None,
) -> tuple[float | None, float | None]:
    """Apply the source's reset and same-hour session accumulation rules."""
    if hour == session_start_hour and minute == session_start_minute:
        session_high = high
        session_low = low
    if (
        hour == session_start_hour
        and minute >= session_start_minute
        and minute < session_end_minute
    ):
        session_high = high if session_high is None else max(session_high, high)
        session_low = low if session_low is None else min(session_low, low)
    return session_high, session_low


def breakout_signal(
    *,
    close: float,
    session_high: float | None,
    session_low: float | None,
    rsi: float | None,
    overbought_level: float,
    oversold_level: float,
    show_signals: bool,
) -> str | None:
    """Return the source entry direction for a completed bar."""
    if not show_signals or session_high is None or session_low is None or rsi is None:
        return None
    if close > session_high and rsi > overbought_level:
        return "LONG"
    if close < session_low and rsi < oversold_level:
        return "SHORT"
    return None


def forecast_levels(
    *,
    session_high: float,
    session_low: float,
    target_offset_points: float,
) -> tuple[float, float, float, float]:
    """Return long target, long stop, short target, and short stop plot levels."""
    return (
        session_high + target_offset_points,
        session_low,
        session_low - target_offset_points,
        session_high,
    )


STRATEGY_SLUG = "session-high-low-rsi-breakout"


class SessionHighLowRsiBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the FMZ session breakout inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    show_signals: bool = True
    session_start_hour: int = 9
    session_start_minute: int = 0
    session_end_hour: int = 9
    session_end_minute: int = 15
    rsi_length: PositiveInt = 14
    overbought_level: float = 60.0
    oversold_level: float = 40.0
    target_offset_points: PositiveFloat = 200.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class SessionHighLowRsiBreakout(Strategy):
    """Trade RSI-confirmed breaks of the source session high and low.

    The FMZ source calculates target and stop levels for plotting but never
    attaches them to orders; they stay informational.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the source fixed 1 BTC ``order_quantity`` maps to
    ``order_fraction``). An opposite signal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders, instead of one order sized as order quantity plus the open position.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    signal bar's high/low breaches the percentage from the actual average entry price
    (rebuilt from the cache after a restart), then latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SessionHighLowRsiBreakoutConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.rsi = WilderRsi(config.rsi_length)
        self._session_high: float | None = None
        self._session_low: float | None = None

    def _validate_config(self) -> None:
        if self.config.session_start_hour not in range(24):
            raise ValueError("session_start_hour must be between 0 and 23")
        if self.config.session_end_hour not in range(24):
            raise ValueError("session_end_hour must be between 0 and 23")
        if self.config.session_start_minute not in range(60):
            raise ValueError("session_start_minute must be between 0 and 59")
        if self.config.session_end_minute not in range(60):
            raise ValueError("session_end_minute must be between 0 and 59")
        if self.config.session_end_minute <= self.config.session_start_minute:
            raise ValueError("session_end_minute must be greater than session_start_minute")
        if self.config.oversold_level >= self.config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        required = self.config.bar_type.spec.timedelta * (self.config.rsi_length + 1)
        if timedelta(days=self.config.warmup_days) < required:
            raise ValueError("warmup_days does not cover RSI initialization")
        config = self.config
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        rsi_value = self._update_state(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending_orders():
            return

        close = bar.close.as_double()
        signal = breakout_signal(
            close=close,
            session_high=self._session_high,
            session_low=self._session_low,
            rsi=rsi_value,
            overbought_level=self.config.overbought_level,
            oversold_level=self.config.oversold_level,
            show_signals=self.config.show_signals,
        )
        if signal == "LONG" and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
        elif signal == "SHORT" and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _update_state(self, bar: Bar) -> float | None:
        timestamp = datetime.fromtimestamp(int(bar.ts_event) / 1_000_000_000, tz=timezone.utc)
        self._session_high, self._session_low = update_session_levels(
            hour=timestamp.hour,
            minute=timestamp.minute,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            session_start_hour=self.config.session_start_hour,
            session_start_minute=self.config.session_start_minute,
            session_end_minute=self.config.session_end_minute,
            session_high=self._session_high,
            session_low=self._session_low,
        )
        return self.rsi.update(bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self.rsi.reset()
        self._session_high = None
        self._session_low = None
        self._exit_pending = False
        self._deferred_entry = None
