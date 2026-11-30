from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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


STRATEGY_SLUG = "double-smoothed-heiken-ashi-trend-following"


class PineEma:
    """Incrementally reproduce Pine Script EMA initialization and updates."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Return the EMA value, or None until enough valid values arrive."""
        if value is None:
            return None
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class DoubleSmoothedHeikenAshiSignal:
    """Calculate completed-bar color transitions from double-smoothed HA values."""

    def __init__(self, ema_length: int, smoothing_length: int) -> None:
        self.open_ema = PineEma(ema_length)
        self.high_ema = PineEma(ema_length)
        self.low_ema = PineEma(ema_length)
        self.close_ema = PineEma(ema_length)
        self.ha_open_ema = PineEma(smoothing_length)
        self.ha_close_ema = PineEma(smoothing_length)
        self._ha_open: float | None = None
        self._ha_close: float | None = None
        self._color: int | None = None

    def update(
        self,
        open_price: float,
        high_price: float,
        low_price: float,
        close_price: float,
    ) -> Literal["enter_long", "exit_long"] | None:
        """Update one completed bar and return a red/green transition action."""
        smoothed_open = self.open_ema.update(open_price)
        smoothed_high = self.high_ema.update(high_price)
        smoothed_low = self.low_ema.update(low_price)
        smoothed_close = self.close_ema.update(close_price)
        values = (smoothed_open, smoothed_high, smoothed_low, smoothed_close)
        if any(value is None for value in values):
            return None

        assert smoothed_open is not None
        assert smoothed_high is not None
        assert smoothed_low is not None
        assert smoothed_close is not None
        ha_close = (
            smoothed_open + smoothed_high + smoothed_low + smoothed_close
        ) / 4.0
        if self._ha_open is None or self._ha_close is None:
            ha_open = (smoothed_open + smoothed_close) / 2.0
        else:
            ha_open = (self._ha_open + self._ha_close) / 2.0
        self._ha_open = ha_open
        self._ha_close = ha_close

        twice_smoothed_open = self.ha_open_ema.update(ha_open)
        twice_smoothed_close = self.ha_close_ema.update(ha_close)
        if twice_smoothed_open is None or twice_smoothed_close is None:
            return None

        color = 0 if twice_smoothed_open > twice_smoothed_close else 1
        previous_color = self._color
        self._color = color
        if color == 1 and previous_color == 0:
            return "enter_long"
        if color == 0 and previous_color == 1:
            return "exit_long"
        return None

    def reset(self) -> None:
        self.open_ema.reset()
        self.high_ema.reset()
        self.low_ema.reset()
        self.close_ema.reset()
        self.ha_open_ema.reset()
        self.ha_close_ema.reset()
        self._ha_open = None
        self._ha_close = None
        self._color = None


class DoubleSmoothedHeikenAshiTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only double-smoothed Heiken Ashi strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 10
    smoothing_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00086


class DoubleSmoothedHeikenAshiTrendFollowing(Strategy):
    """Enter long on red-to-green transitions and exit on green-to-red transitions.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed ``trade_size`` of 1.0 HYPE maps to
    ``order_fraction``). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: DoubleSmoothedHeikenAshiTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal = DoubleSmoothedHeikenAshiSignal(
            config.ema_length,
            config.smoothing_length,
        )
        self._exit_pending = False
        required_bars = config.ema_length + config.smoothing_length
        required_warmup = config.bar_type.spec.timedelta * required_bars
        if timedelta(days=config.warmup_days) < required_warmup:
            raise ValueError(
                f"warmup_days does not cover the required {required_bars} bars",
            )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        action = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if action is None or self._has_pending_orders():
            return
        if action == "exit_long":
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action == "enter_long" and not is_long:
            self._enter_long(bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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

    def _update_signal(self, bar: Bar) -> Literal["enter_long", "exit_long"] | None:
        return self.signal.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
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

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.signal.reset()

    def on_reset(self) -> None:
        self._exit_pending = False
        self.signal.reset()
