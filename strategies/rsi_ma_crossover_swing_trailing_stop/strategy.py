from __future__ import annotations

from collections import deque
from datetime import UTC
from datetime import datetime
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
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

STRATEGY_SLUG = "rsi-ma-crossover-swing-trailing-stop"


def crossover_signals(
    previous_rsi: float | None,
    previous_ma: float | None,
    rsi_value: float,
    ma_value: float | None,
) -> tuple[bool, bool]:
    """Return Pine-compatible RSI crossover and crossunder signals."""
    if previous_rsi is None or previous_ma is None or ma_value is None:
        return False, False
    return (
        previous_rsi <= previous_ma and rsi_value > ma_value,
        previous_rsi >= previous_ma and rsi_value < ma_value,
    )


def source_trade_decision(
    *,
    direction: int,
    entry_price: float,
    close_price: float,
    trail_high: float | None,
    trail_low: float | None,
    long_signal: bool,
    short_signal: bool,
    loss_count: int,
    sl_pct: float,
    tp_pct: float,
    trail_points: float,
) -> tuple[int, str, int, float | None, float | None]:
    """Return entry direction, exit reason, loss count, trail high, and trail low."""
    if direction == 0:
        if loss_count < 2 and long_signal:
            return 1, "", loss_count, close_price, None
        if loss_count < 2 and short_signal:
            return -1, "", loss_count, None, close_price
        return 0, "", loss_count, trail_high, trail_low

    if direction > 0:
        next_high = max(trail_high if trail_high is not None else close_price, close_price)
        if close_price <= next_high - trail_points:
            return 0, "TRAIL", loss_count + 1, next_high, trail_low
        if short_signal:
            return 0, "REVERSAL", loss_count, next_high, trail_low
        if close_price >= entry_price * (1.0 + tp_pct / 100.0):
            return 0, "TP", loss_count, next_high, trail_low
        if close_price <= entry_price * (1.0 - sl_pct / 100.0):
            return 0, "SL", loss_count + 1, next_high, trail_low
        return direction, "", loss_count, next_high, trail_low

    next_low = min(trail_low if trail_low is not None else close_price, close_price)
    if close_price >= next_low + trail_points:
        return 0, "TRAIL", loss_count + 1, trail_high, next_low
    if long_signal:
        return 0, "REVERSAL", loss_count, trail_high, next_low
    if close_price <= entry_price * (1.0 - tp_pct / 100.0):
        return 0, "TP", loss_count, trail_high, next_low
    if close_price >= entry_price * (1.0 + sl_pct / 100.0):
        return 0, "SL", loss_count + 1, trail_high, next_low
    return direction, "", loss_count, trail_high, next_low


class RsiMaCrossoverSwingTrailingStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    ma_length: PositiveInt = 14
    ma_type: str = "SMA"
    sl_pct: PositiveFloat = 1.5
    tp_pct: float = 2.5
    trail_points: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.75
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.9


class RsiMaCrossoverSwingTrailingStop(Strategy):
    """Closed-bar implementation of FMZ strategy 491890.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The source ``capital_per_trade / close x
      lot_size`` quantity (a constant 750000 notional) is replaced by the shared
      capital-fraction decision against the Runtime exposure snapshot (``order_fraction``
      0.75 of the 1000000 initial capital at leverage 1). Every exit (trail, reversal,
      take-profit, stop) closes the actual position reduce-only, cancels open orders and
      latches until flat with nothing pending; a reversal never opens on the same bar.
      After a restart an open position without recorded state has its entry price rebuilt
      from the actual average entry, or is closed through the latch when no strategy
      position record exists. Shutdown now closes the position reduce-only.
    """

    def __init__(self, config: RsiMaCrossoverSwingTrailingStopConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.ma_type not in {"SMA", "EMA"}:
            raise ValueError("ma_type must be SMA or EMA")
        if not 0.1 <= float(config.sl_pct) < 100.0:
            raise ValueError("sl_pct must be at least 0.1 and below 100")
        if config.tp_pct < 0.0:
            raise ValueError("tp_pct must be non-negative")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_length, MovingAverageType.WILDER)
        self._rsi_values: deque[float] = deque(maxlen=config.ma_length)
        self._ema_value: float | None = None
        self._previous_rsi: float | None = None
        self._previous_ma: float | None = None
        self._entry_price = 0.0
        self._trail_high: float | None = None
        self._trail_low: float | None = None
        self._loss_count = 0
        self._exit_pending = False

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
            values = self._update_indicators(data.close.as_double())
            if values is not None:
                self._remember_values(*values)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signals = self._signals(bar.close.as_double())
        if signals is not None:
            self._trade(bar, *signals)
        # The source reset is an exact bar timestamp check evaluated after exits.
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        if bar_time.hour == 9 and bar_time.minute == 15:
            self._loss_count = 0

    def _signals(self, close_price: float) -> tuple[bool, bool] | None:
        """Update the indicators and return the source crossover signals when ready."""
        values = self._update_indicators(close_price)
        if values is None:
            return None
        rsi_value, ma_value = values
        signals = crossover_signals(
            self._previous_rsi,
            self._previous_ma,
            rsi_value,
            ma_value,
        )
        self._remember_values(rsi_value, ma_value)
        return signals

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._entry_price <= 0.0:
            # Restart without recorded state: rebuild from the actual fill or exit.
            if not self._rebuild_entry():
                self._latch_exit(True)
                return
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        close_price = bar.close.as_double()
        direction = 1 if is_long else -1 if is_short else 0
        target, _exit_reason, next_losses, next_high, next_low = source_trade_decision(
            direction=direction,
            entry_price=self._entry_price,
            close_price=close_price,
            trail_high=self._trail_high,
            trail_low=self._trail_low,
            long_signal=long_signal,
            short_signal=short_signal,
            loss_count=self._loss_count,
            sl_pct=self.config.sl_pct,
            tp_pct=self.config.tp_pct,
            trail_points=self.config.trail_points,
        )
        self._loss_count = next_losses
        self._trail_high = next_high
        self._trail_low = next_low
        if target == direction:
            return
        if direction == 0:
            self._entry_price = close_price
            self._enter(OrderSide.BUY if target > 0 else OrderSide.SELL, close_price)
            return
        self._clear_trade_state()
        self._latch_exit(True)

    def _rebuild_entry(self) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        self._trail_high = None
        self._trail_low = None
        return True

    def _clear_trade_state(self) -> None:
        self._entry_price = 0.0
        self._trail_high = None
        self._trail_low = None

    def _update_indicators(self, close_price: float) -> tuple[float, float | None] | None:
        """Update RSI and its selected moving average for one completed bar."""
        self.rsi.update_raw(close_price)
        if not self.rsi.initialized:
            return None
        rsi_value = self.rsi.value * 100.0
        self._rsi_values.append(rsi_value)
        if self.config.ma_type == "SMA":
            ma_value = (
                sum(self._rsi_values) / self.config.ma_length
                if len(self._rsi_values) == self.config.ma_length
                else None
            )
        else:
            alpha = 2.0 / (self.config.ma_length + 1.0)
            self._ema_value = (
                rsi_value
                if self._ema_value is None
                else alpha * rsi_value + (1.0 - alpha) * self._ema_value
            )
            ma_value = self._ema_value
        return rsi_value, ma_value

    def _remember_values(self, rsi_value: float, ma_value: float | None) -> None:
        self._previous_rsi = rsi_value
        self._previous_ma = ma_value

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._rsi_values.clear()
        self._ema_value = None
        self._previous_rsi = None
        self._previous_ma = None
        self._clear_trade_state()
        self._loss_count = 0
        self._exit_pending = False
