from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "trading-the-equity-curve-position-sizing-example"


class _PineSuperTrend:
    """Track Pine-compatible SuperTrend bands and direction."""

    def __init__(self, factor: float) -> None:
        self.factor = factor
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.line: float | None = None
        self.previous_close: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[float, int]:
        """Return the active line and Pine direction, where -1 is bullish."""
        midpoint = (high + low) / 2.0
        raw_upper = midpoint + self.factor * atr
        raw_lower = midpoint - self.factor * atr
        previous_line = self.line

        if self.upper_band is None or self.lower_band is None or self.previous_close is None:
            upper = raw_upper
            lower = raw_lower
            direction = 1
        else:
            previous_upper = self.upper_band
            previous_lower = self.lower_band
            upper = (
                raw_upper
                if raw_upper < previous_upper or self.previous_close > previous_upper
                else previous_upper
            )
            lower = (
                raw_lower
                if raw_lower > previous_lower or self.previous_close < previous_lower
                else previous_lower
            )
            if previous_line == previous_upper:
                direction = -1 if close > upper else 1
            else:
                direction = 1 if close < lower else -1

        line = lower if direction == -1 else upper
        self.upper_band = upper
        self.lower_band = lower
        self.line = line
        self.previous_close = close
        self.direction = direction
        return line, direction

    def reset(self) -> None:
        self.upper_band = None
        self.lower_band = None
        self.line = None
        self.previous_close = None
        self.direction = 1


class _SignalState:
    """Calculate the source CMO, momentum, and crossover conditions from closes."""

    def __init__(self, cmo_length: int, cmo_signal_length: int, momentum_length: int) -> None:
        self.cmo_length = cmo_length
        self.cmo_signal_length = cmo_signal_length
        self.momentum_length = momentum_length
        history_size = max(cmo_length + 1, momentum_length + 2)
        self.closes: deque[float] = deque(maxlen=history_size)
        self.cmo_values: deque[float] = deque(maxlen=cmo_signal_length)
        self.previous_cmo: float | None = None
        self.previous_signal: float | None = None

    def update(self, close: float) -> tuple[bool, bool, float | None, float | None]:
        """Return CMO cross-up, cross-down, momentum, and momentum change."""
        self.closes.append(close)
        if len(self.closes) < self.cmo_length + 1:
            return False, False, None, None

        closes = list(self.closes)
        changes = [closes[index] - closes[index - 1] for index in range(1, len(closes))]
        recent_changes = changes[-self.cmo_length :]
        gains = sum(max(change, 0.0) for change in recent_changes)
        losses = sum(max(-change, 0.0) for change in recent_changes)
        denominator = gains + losses
        cmo = 0.0 if denominator == 0.0 else 100.0 * (gains - losses) / denominator
        self.cmo_values.append(cmo)

        signal = None
        if len(self.cmo_values) == self.cmo_signal_length:
            signal = sum(self.cmo_values) / self.cmo_signal_length
        crossed_up = (
            signal is not None
            and self.previous_cmo is not None
            and self.previous_signal is not None
            and cmo > signal
            and self.previous_cmo <= self.previous_signal
        )
        crossed_down = (
            signal is not None
            and self.previous_cmo is not None
            and self.previous_signal is not None
            and cmo < signal
            and self.previous_cmo >= self.previous_signal
        )
        self.previous_cmo = cmo
        self.previous_signal = signal

        momentum = None
        momentum_change = None
        if len(closes) >= self.momentum_length + 1:
            momentum = close - closes[-self.momentum_length - 1]
        if len(closes) >= self.momentum_length + 2:
            previous_momentum = closes[-2] - closes[-self.momentum_length - 2]
            momentum_change = momentum - previous_momentum if momentum is not None else None
        return crossed_up, crossed_down, momentum, momentum_change

    def reset(self) -> None:
        self.closes.clear()
        self.cmo_values.clear()
        self.previous_cmo = None
        self.previous_signal = None


def _size_multiplier(config, equity_downtrend: bool) -> float:
    """Bounded equity-curve multiplier on ``order_fraction`` (1.0 outside a downtrend)."""
    if not config.use_equity_curve_sizing or not equity_downtrend:
        return 1.0
    adjustment = float(config.size_adjustment_percent) / 100.0
    return 1.0 - adjustment if config.size_adjustment_mode == "reduce" else 1.0 + adjustment


def _max_size_multiplier(config) -> float:
    if not config.use_equity_curve_sizing or config.size_adjustment_mode == "reduce":
        return 1.0
    return 1.0 + float(config.size_adjustment_percent) / 100.0


class TradingTheEquityCurvePositionSizingExampleConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_equity_curve_sizing: bool = True
    slow_equity_period: PositiveInt = 25
    fast_equity_period: PositiveInt = 9
    use_fast_slow_equity: bool = True
    size_adjustment_mode: str = "reduce"
    size_adjustment_percent: PositiveFloat = 50.0
    cmo_length: PositiveInt = 9
    cmo_signal_length: PositiveInt = 10
    supertrend_atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    momentum_length: PositiveInt = 12
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class TradingTheEquityCurvePositionSizingExample(Strategy):
    """Trade CMO crosses with momentum and SuperTrend confirmation.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source
    ``initial_equity_percent`` 10 maps to ``order_fraction`` 0.1 at leverage 1; when the
    equity-curve rule reports a downtrend the size is scaled by a bounded
    ``strategy_size_multiplier`` (1 - or 1 + ``size_adjustment_percent``/100) of that
    budget instead of the marked account equity. The equity curve uses
    ``initial_capital`` plus this instrument's realized and unrealized PnL (no account
    balance read). A reversal closes reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat. Added loss exit (not in the source): a
    completed-bar breach of ``stop_loss_pct`` from the actual average fill cancels open
    orders and closes reduce-only through a persistent latch until flat with nothing
    pending; a position without a strategy record is closed the same way.
    """

    def __init__(self, config: TradingTheEquityCurvePositionSizingExampleConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.size_adjustment_percent > 100.0:
            raise ValueError("size_adjustment_percent must be <= 100")
        if config.fast_equity_period > config.slow_equity_period:
            raise ValueError("fast_equity_period must be <= slow_equity_period")
        if config.size_adjustment_mode not in {"reduce", "increase"}:
            raise ValueError("size_adjustment_mode must be reduce or increase")
        if config.size_adjustment_mode == "reduce" and config.size_adjustment_percent >= 100.0:
            raise ValueError("size_adjustment_percent must be below 100 when reducing size")
        if config.order_fraction * _max_size_multiplier(config) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x maximum equity multiplier exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(
            config.supertrend_atr_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._supertrend = _PineSuperTrend(config.supertrend_factor)
        self._signals = _SignalState(
            config.cmo_length,
            config.cmo_signal_length,
            config.momentum_length,
        )
        self._equity_values: deque[float] = deque(maxlen=config.slow_equity_period)
        self._downtrend_active = False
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
            self._update_indicators(data, self.config.initial_capital)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        equity = self._strategy_equity()
        crossed_up, crossed_down, momentum, momentum_change, line, direction = (
            self._update_indicators(bar, equity)
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if (
            not self.atr.initialized
            or momentum is None
            or momentum_change is None
            or line is None
            or self._has_pending()
        ):
            return

        long_entry = (
            crossed_up
            and momentum > 0.0
            and momentum_change > 0.0
            and direction < 0
            and close > line
        )
        short_entry = (
            crossed_down
            and momentum < 0.0
            and momentum_change < 0.0
            and direction > 0
            and close < line
        )
        # Pine entries reverse an opposite net position and ignore same-side entries.
        if (long_entry and not is_long) or (short_entry and not is_short):
            self._downtrend_active = self._equity_downtrend(equity)
        if long_entry and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_entry and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _update_indicators(
        self,
        bar: Bar,
        equity: float,
    ) -> tuple[bool, bool, float | None, float | None, float | None, int]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        crossed_up, crossed_down, momentum, momentum_change = self._signals.update(close)
        seeded_equity = max(equity, self.config.initial_capital * 0.10)
        self._equity_values.append(seeded_equity)
        if not self.atr.initialized:
            return crossed_up, crossed_down, momentum, momentum_change, None, 1
        line, direction = self._supertrend.update(high, low, close, self.atr.value)
        return crossed_up, crossed_down, momentum, momentum_change, line, direction

    def _strategy_equity(self) -> float:
        """Strategy equity from initial_capital plus this instrument's realized and open PnL."""
        equity = float(self.config.initial_capital)
        for pnl in (
            self.portfolio.realized_pnl(self.config.instrument_id),
            self.portfolio.unrealized_pnl(self.config.instrument_id),
        ):
            if pnl is not None:
                equity += pnl.as_double()
        return equity

    def _equity_downtrend(self, current_equity: float) -> bool:
        if len(self._equity_values) < self.config.slow_equity_period:
            return False
        values = list(self._equity_values)
        slow_average = sum(values[-self.config.slow_equity_period :]) / self.config.slow_equity_period
        if self.config.use_fast_slow_equity:
            fast_average = sum(values[-self.config.fast_equity_period :]) / self.config.fast_equity_period
            return fast_average < slow_average
        return current_equity < slow_average

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                strategy_size_multiplier=_size_multiplier(c, getattr(self, "_downtrend_active", False)),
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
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

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._supertrend.reset()
        self._signals.reset()
        self._equity_values.clear()
        self._downtrend_active = False
        self._exit_pending = False
        self._deferred_entry = None
