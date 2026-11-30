from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-bollinger-macd"

class DualMovingAverageBollingerMacdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD and Bollinger breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    profit_target: PositiveFloat = 60.0
    stop_loss: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _MacdBollingerSignal:
    """Calculate Pine-style MACD crossovers and population Bollinger bands."""

    def __init__(
        self,
        fast_length: int,
        slow_length: int,
        signal_length: int,
        bb_length: int,
        bb_multiplier: float,
    ) -> None:
        self.fast_alpha = 2.0 / (fast_length + 1.0)
        self.slow_alpha = 2.0 / (slow_length + 1.0)
        self.signal_alpha = 2.0 / (signal_length + 1.0)
        self.bb_length = bb_length
        self.bb_multiplier = bb_multiplier
        self.closes: deque[float] = deque(maxlen=bb_length)
        self.fast_ema: float | None = None
        self.slow_ema: float | None = None
        self.signal_ema: float | None = None
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None

    def update(self, close: float) -> int:
        """Return 1 for a long signal, -1 for a short signal, or 0."""
        if self.fast_ema is None or self.slow_ema is None:
            self.fast_ema = close
            self.slow_ema = close
        else:
            self.fast_ema += self.fast_alpha * (close - self.fast_ema)
            self.slow_ema += self.slow_alpha * (close - self.slow_ema)

        macd = self.fast_ema - self.slow_ema
        if self.signal_ema is None:
            self.signal_ema = macd
        else:
            self.signal_ema += self.signal_alpha * (macd - self.signal_ema)

        self.closes.append(close)
        direction = 0
        if len(self.closes) == self.bb_length:
            basis = sum(self.closes) / self.bb_length
            variance = sum((value - basis) ** 2 for value in self.closes) / self.bb_length
            width = sqrt(variance) * self.bb_multiplier
            self.upper_band = basis + width
            self.lower_band = basis - width
            crossed_up = (
                self.previous_macd is not None
                and self.previous_signal is not None
                and self.previous_macd <= self.previous_signal
                and macd > self.signal_ema
            )
            crossed_down = (
                self.previous_macd is not None
                and self.previous_signal is not None
                and self.previous_macd >= self.previous_signal
                and macd < self.signal_ema
            )
            if crossed_up and close > self.upper_band:
                direction = 1
            elif crossed_down and close < self.lower_band:
                direction = -1

        self.previous_macd = macd
        self.previous_signal = self.signal_ema
        return direction

    def reset(self) -> None:
        """Clear all rolling indicator state."""
        self.closes.clear()
        self.fast_ema = None
        self.slow_ema = None
        self.signal_ema = None
        self.previous_macd = None
        self.previous_signal = None
        self.upper_band = None
        self.lower_band = None


class _FloatingPointExit:
    """Track the point-based exit prices refreshed after each completed bar."""

    def __init__(self, profit_target: float, stop_loss: float) -> None:
        self.profit_target = profit_target
        self.stop_loss = stop_loss
        self.take_profit: float | None = None
        self.stop: float | None = None
        self.is_long: bool | None = None

    def refresh(self, close: float, is_long: bool) -> None:
        """Set exit prices from the latest close as in the FMZ source."""
        self.is_long = is_long
        if is_long:
            self.take_profit = close + self.profit_target
            self.stop = close - self.stop_loss
        else:
            self.take_profit = close - self.profit_target
            self.stop = close + self.stop_loss

    def touched(self, high: float, low: float, is_long: bool) -> bool:
        """Return whether the active target or stop was crossed within a bar."""
        if self.is_long != is_long or self.take_profit is None or self.stop is None:
            return False
        if is_long:
            return high >= self.take_profit or low <= self.stop
        return low <= self.take_profit or high >= self.stop

    def reset(self) -> None:
        """Clear active exit levels."""
        self.take_profit = None
        self.stop = None
        self.is_long = None


class DualMovingAverageBollingerMacd(Strategy):
    """Trade symmetric MACD crossovers confirmed by Bollinger breakouts.

    Exit levels use absolute price points and are refreshed from every close,
    matching the repeated strategy exit calls in the FMZ source.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy 0.95 of account balance maps to ``order_fraction``).
    An opposite signal closes reduce-only first and opens only in ``on_position_closed``
    once the account is flat with no pending orders. The source 30-point stop is about half
    the HYPE price and effectively inert, so the added ``stop_loss_pct`` loss exit closes
    when a completed bar breaches the percentage from the actual average entry price. Full
    exits latch: cancel open orders and keep closing reduce-only until actually flat with
    nothing pending, with no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualMovingAverageBollingerMacdConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal = _MacdBollingerSignal(
            fast_length=config.fast_length,
            slow_length=config.slow_length,
            signal_length=config.signal_length,
            bb_length=config.bb_length,
            bb_multiplier=config.bb_multiplier,
        )
        self.exit = _FloatingPointExit(config.profit_target, config.stop_loss)
        self.pending_side: OrderSide | None = None
        self.last_close: float | None = None
        self._exit_pending = False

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
            self.signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                self.signal.update(close)
                self.last_close = close
                return
            is_long = is_short = in_position = False
        if in_position:
            high = bar.high.as_double()
            low = bar.low.as_double()
            if self._stop_hit(high, low, is_long=is_long) or self.exit.touched(high, low, is_long):
                self._latch_exit(True)
                self.signal.update(close)
                self.last_close = close
                return
            self.exit.refresh(close, is_long)

        self.last_close = close
        direction = self.signal.update(close)
        if direction == 0 or self._has_active_orders():
            return
        self._apply_signal(OrderSide.BUY if direction > 0 else OrderSide.SELL)

    def _apply_signal(self, side: OrderSide) -> None:
        """Keep matching positions and reverse an opposing net position."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self.pending_side = side
            self.exit.reset()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self.pending_side = None
        self._enter(side)

    def on_position_opened(self, event) -> None:
        """Activate exit levels from the signal close after an entry fills."""
        if event.instrument_id != self.config.instrument_id or self.last_close is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        self.exit.refresh(self.last_close, is_long)

    def on_position_closed(self, event) -> None:
        """Complete a requested reversal after the previous position closes."""
        if event.instrument_id != self.config.instrument_id:
            return
        self.exit.reset()
        if self.pending_side is None:
            return
        if self._exit_pending or not self._is_flat() or self._has_active_orders():
            self.pending_side = None
            return
        side = self.pending_side
        self.pending_side = None
        self._enter(side)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.pending_side = None
        self.exit.reset()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_active_orders():
            return True
        self._exit_pending = False
        return False

    def _has_active_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        if self.last_close is None:
            return
        quantity = self._position_quantity(self.last_close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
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
        self.pending_side = None
        self.exit.reset()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.pending_side = None
        self.last_close = None
        self.signal.reset()
        self.exit.reset()
