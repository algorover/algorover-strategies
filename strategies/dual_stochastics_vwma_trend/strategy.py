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


STRATEGY_SLUG = "dual-stochastics-vwma-trend"


class DualStochasticsVwmaTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the dual-stochastic VWMA long-only strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 30
    long_period: PositiveInt = 90
    smoothing: PositiveInt = 2
    vwma_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 122
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class _RollingSma:
    """Maintain a Pine-compatible rolling arithmetic mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0

    def update(self, value: float) -> float | None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.period:
            self.total -= self.values.popleft()
        if len(self.values) < self.period:
            return None
        return self.total / self.period

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _RollingVwma:
    """Maintain a rolling volume-weighted mean of a derived series."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[tuple[float, float]] = deque()
        self.weighted_total = 0.0
        self.volume_total = 0.0

    def update(self, value: float, volume: float) -> float | None:
        self.values.append((value, volume))
        self.weighted_total += value * volume
        self.volume_total += volume
        if len(self.values) > self.period:
            old_value, old_volume = self.values.popleft()
            self.weighted_total -= old_value * old_volume
            self.volume_total -= old_volume
        if len(self.values) < self.period or self.volume_total == 0.0:
            return None
        return self.weighted_total / self.volume_total

    def reset(self) -> None:
        self.values.clear()
        self.weighted_total = 0.0
        self.volume_total = 0.0


class DualStochasticsVwmaTrendStrategy(Strategy):
    """Enter long on a neutral-to-rising transition and exit on neutral-to-falling.

    The source fixed 1-unit entry maps to ``order_fraction`` of initial_capital x
    leverage and goes through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage below the
    actual average entry, then latches (cancel open orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: DualStochasticsVwmaTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.short_highs: deque[float] = deque(maxlen=config.short_period)
        self.short_lows: deque[float] = deque(maxlen=config.short_period)
        self.long_highs: deque[float] = deque(maxlen=config.long_period)
        self.long_lows: deque[float] = deque(maxlen=config.long_period)
        self.short_average = _RollingSma(config.smoothing)
        self.long_average = _RollingSma(config.smoothing)
        self.vwma = _RollingVwma(config.vwma_period)
        self.previous_ts: float | None = None
        self.previous_tsl: float | None = None
        self.previous_color = 0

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        action = self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if action == 0:
            return
        if self._has_pending():
            return

        if action > 0 and not is_long:
            self._enter(bar.close.as_double())
        elif action < 0 and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _update_indicators(self, bar: Bar) -> int:
        """Update the source series and return 1 for entry, -1 for exit, or 0."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        short_k = self._update_stochastic(
            high=high,
            low=low,
            close=close,
            highs=self.short_highs,
            lows=self.short_lows,
            average=self.short_average,
        )
        long_k = self._update_stochastic(
            high=high,
            low=low,
            close=close,
            highs=self.long_highs,
            lows=self.long_lows,
            average=self.long_average,
        )
        if short_k is None or long_k is None:
            return 0

        ts = short_k + long_k
        tsl = self.vwma.update(ts, volume)
        current_color = self._trend_color(
            previous_ts=self.previous_ts,
            current_ts=ts,
            previous_tsl=self.previous_tsl,
            current_tsl=tsl,
        )
        action = self._transition_action(self.previous_color, current_color)
        self.previous_ts = ts
        if tsl is not None:
            self.previous_tsl = tsl
        self.previous_color = current_color
        return action

    @staticmethod
    def _update_stochastic(
        *,
        high: float,
        low: float,
        close: float,
        highs: deque[float],
        lows: deque[float],
        average: _RollingSma,
    ) -> float | None:
        """Return the smoothed stochastic value after updating its rolling window."""
        highs.append(high)
        lows.append(low)
        if len(highs) < highs.maxlen:
            return None
        highest = max(highs)
        lowest = min(lows)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        return average.update(raw)

    @staticmethod
    def _trend_color(
        *,
        previous_ts: float | None,
        current_ts: float,
        previous_tsl: float | None,
        current_tsl: float | None,
    ) -> int:
        """Return 1 for lime, -1 for red, and 0 for Pine's yellow state."""
        if previous_ts is None or previous_tsl is None or current_tsl is None:
            return 0
        if current_ts > previous_ts and current_tsl > previous_tsl:
            return 1
        if current_ts < previous_ts and current_tsl < previous_tsl:
            return -1
        return 0

    @staticmethod
    def _transition_action(previous_color: int, current_color: int) -> int:
        """Map Pine color transitions to the source long-entry and long-exit actions."""
        if previous_color == 0 and current_color == 1:
            return 1
        if previous_color == 0 and current_color == -1:
            return -1
        return 0

    def _enter(self, price: float) -> None:
        """Submit the source long market entry through managed sizing."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.short_highs.clear()
        self.short_lows.clear()
        self.long_highs.clear()
        self.long_lows.clear()
        self.short_average.reset()
        self.long_average.reset()
        self.vwma.reset()
        self.previous_ts = None
        self.previous_tsl = None
        self.previous_color = 0
        self._exit_pending = False
