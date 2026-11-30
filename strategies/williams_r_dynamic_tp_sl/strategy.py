from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "williams-r-dynamic-tp-sl"


class WilliamsRDynamicTpSlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_ticks: PositiveInt = 60
    stop_loss_ticks: PositiveInt = 60
    williams_period: PositiveInt = 21
    ema_period: PositiveInt = 13
    use_specific_hours: bool = False
    start_hour: int = 9
    start_minute: int = 0
    end_hour: int = 11
    end_minute: int = 0
    trade_direction: str = "Both"
    enable_minutes_before_after: bool = True
    minutes_before: int = 10
    minutes_after: int = 10
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


class _WilliamsRState:
    """Rolling Williams percent R plus its plotted Pine-compatible EMA."""

    def __init__(self, period: int, ema_period: int) -> None:
        self.period = period
        self.ema_period = ema_period
        self.highs: deque[float] = deque(maxlen=period)
        self.lows: deque[float] = deque(maxlen=period)
        self.ema_seed: list[float] = []
        self.value: float | None = None
        self.ema: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Update state and return the current Williams percent R value."""
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.period:
            self.value = None
            return None

        highest = max(self.highs)
        lowest = min(self.lows)
        spread = highest - lowest
        self.value = None if spread == 0.0 else 100.0 * (close - highest) / spread
        if self.value is not None:
            self._update_ema(self.value)
        return self.value

    def _update_ema(self, value: float) -> None:
        if self.ema is None:
            self.ema_seed.append(value)
            if len(self.ema_seed) == self.ema_period:
                self.ema = sum(self.ema_seed) / self.ema_period
            return
        alpha = 2.0 / (self.ema_period + 1.0)
        self.ema = alpha * value + (1.0 - alpha) * self.ema

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.ema_seed.clear()
        self.value = None
        self.ema = None


class WilliamsRDynamicTpSl(Strategy):
    """Williams percent R crossings with tick-based profit and loss exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1.0 SOL trade size maps to ``order_fraction``
    at the benchmark-window median close). Reversals close reduce-only first and open only
    in ``on_position_closed`` once the account is flat with nothing pending. The source
    tick stop/take-profit exits latch (cancel open orders, keep closing) until flat; after a
    restart the entry reference is rebuilt from the actual average fill, and a net position
    without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, restart guard.
    """

    BUY_THRESHOLD = -80.0
    SELL_THRESHOLD = -20.0

    def __init__(self, config: WilliamsRDynamicTpSlConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_ticks < 1:
            raise ValueError("stop_loss_ticks must be at least 1")
        self.instrument: Instrument | None = None
        self.indicator = _WilliamsRState(config.williams_period, config.ema_period)
        self._previous_williams: float | None = None
        self._entry_price: float | None = None
        self._pending_entry_price: float | None = None
        self._pending_reversal_side: OrderSide | None = None
        self._pending_reversal_price: float | None = None
        self._was_position_open = False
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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        side = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        is_open = is_long or is_short
        if self._exit_pending and self._latch_exit(is_open):
            return
        if self._has_pending():
            return
        self._sync_position_state(is_open)

        if is_open:
            if self._entry_price is None:
                # Restart: rebuild the source entry reference from the actual average fill.
                self._entry_price = self._recorded_entry()
            if self._entry_price is None or self._exit_triggered(
                is_long=is_long,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
            ):
                self._latch_exit(True)
                return
            if (is_long and side == OrderSide.SELL) or (is_short and side == OrderSide.BUY):
                self._pending_reversal_side = side
                self._pending_reversal_price = bar.close.as_double()
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if side is not None:
            self._enter(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        """Submit the opposite entry after a source-equivalent reversal closes."""
        if event.instrument_id != self.config.instrument_id:
            return
        if self._pending_reversal_side is None or self._pending_reversal_price is None:
            return
        side = self._pending_reversal_side
        price = self._pending_reversal_price
        self._pending_reversal_side = None
        self._pending_reversal_price = None
        self._was_position_open = False
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _recorded_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal_side = None
        self._pending_reversal_price = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False


    def _update_signal(self, bar: Bar) -> OrderSide | None:
        current = self.indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        side = self._signal_side(
            previous=self._previous_williams,
            current=current,
            allow_long=self.config.trade_direction in {"Buy Only", "Both"},
            allow_short=self.config.trade_direction in {"Sell Only", "Both"},
            time_allowed=self._time_allowed(bar.ts_event),
        )
        self._previous_williams = current
        return side

    @classmethod
    def _signal_side(
        cls,
        *,
        previous: float | None,
        current: float | None,
        allow_long: bool,
        allow_short: bool,
        time_allowed: bool,
    ) -> OrderSide | None:
        """Return the source signal direction after crossing and time checks."""
        if previous is None or current is None or not time_allowed:
            return None
        if allow_long and previous <= cls.BUY_THRESHOLD < current:
            return OrderSide.BUY
        if allow_short and previous >= cls.SELL_THRESHOLD > current:
            return OrderSide.SELL
        return None

    def _time_allowed(self, timestamp_ns: int) -> bool:
        moment = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=timezone.utc)
        minute = moment.minute
        if self.config.enable_minutes_before_after:
            near_hour = minute >= 60 - self.config.minutes_before or minute <= self.config.minutes_after
        else:
            near_hour = minute == 0
        if not near_hour:
            return False
        if not self.config.use_specific_hours:
            return True
        current = moment.hour * 60 + minute
        start = self.config.start_hour * 60 + self.config.start_minute
        end = self.config.end_hour * 60 + self.config.end_minute
        return start <= current <= end

    @staticmethod
    def _minute_allowed(
        minute: int,
        *,
        enabled: bool,
        minutes_before: int,
        minutes_after: int,
    ) -> bool:
        """Pure helper returning whether a minute matches the source window."""
        if not enabled:
            return minute == 0
        return minute >= 60 - minutes_before or minute <= minutes_after

    def _sync_position_state(self, is_open: bool) -> None:
        if is_open and not self._was_position_open:
            self._entry_price = self._pending_entry_price
        elif not is_open:
            self._entry_price = None
        self._was_position_open = is_open

    def _exit_triggered(self, *, is_long: bool, high: float, low: float) -> bool:
        """Return whether the bar touches the source tick-based TP or SL."""
        if self._entry_price is None or self.instrument is None:
            return False
        tick_size = self.instrument.price_increment.as_double()
        profit_distance = self.config.take_profit_ticks * tick_size
        loss_distance = self.config.stop_loss_ticks * tick_size
        if is_long:
            return low <= self._entry_price - loss_distance or high >= self._entry_price + profit_distance
        return high >= self._entry_price + loss_distance or low <= self._entry_price - profit_distance

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._pending_entry_price = price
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self._previous_williams = None
        self._entry_price = None
        self._pending_entry_price = None
        self._pending_reversal_side = None
        self._pending_reversal_price = None
        self._was_position_open = False
        self._exit_pending = False
