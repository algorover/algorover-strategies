from __future__ import annotations

from collections import deque
from datetime import UTC, datetime, timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "double-moving-average-crossover-trading-strategy"


class DoubleMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 15
    slow_period: PositiveInt = 95
    ma_type: str = "EMA"
    strategy_tester: bool = True
    entry_session: str = "2200-1200"
    trade_on_session_start: bool = True
    fixed_tp_sl: bool = False
    fixed_take_profit: PositiveFloat = 10.0
    fixed_stop_loss: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class _WindowMovingAverage:
    """Calculate source-compatible SMA or WMA values from closing prices."""

    def __init__(self, period: int, weighted: bool) -> None:
        self.period = period
        self.weighted = weighted
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        if self.weighted:
            denominator = self.period * (self.period + 1) / 2
            return sum((index + 1) * item for index, item in enumerate(self.values)) / denominator
        return sum(self.values) / self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class DoubleMovingAverageCrossover(Strategy):
    """Trade the FMZ 429147 dual moving-average crossover flow.

    The strategy evaluates the selected moving averages on 15-minute bars. It
    reverses on crosses during the configured UTC session and, when flat,
    enters with the prevailing average relationship on the session's first
    bar. Fixed price-distance exits are disabled by the source default.

    Strategy Refactor V3: the source fixed one-contract quantity is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot. An
    opposite cross closes reduce-only first and opens the new side only from
    ``on_position_closed`` once the account is flat with no pending orders (a same-side
    cross keeps the existing position instead of closing and re-buying it). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DoubleMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.ma_type not in {"EMA", "WMA", "SMA"}:
            raise ValueError("ma_type must be EMA, WMA, or SMA")
        self._session_start, self._session_end = self._parse_session(config.entry_session)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        weighted = config.ma_type == "WMA"
        if config.ma_type == "EMA":
            self._fast_ma = ExponentialMovingAverage(int(config.fast_period))
            self._slow_ma = ExponentialMovingAverage(int(config.slow_period))
        else:
            self._fast_ma = _WindowMovingAverage(int(config.fast_period), weighted)
            self._slow_ma = _WindowMovingAverage(int(config.slow_period), weighted)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._was_in_session = False
        self._fixed_entry_price: float | None = None
        self._fixed_entry_side: OrderSide | None = None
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
            self._advance_averages(data.close.as_double())
            self._was_in_session = self._in_session(data.ts_event)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal, fast_value, slow_value = self._advance_averages(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if fast_value is None or slow_value is None or not self.config.strategy_tester:
            return

        in_session = self._in_session(bar.ts_event)
        session_started = in_session and not self._was_in_session
        self._was_in_session = in_session
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._fixed_entry_price = None
            self._fixed_entry_side = None
            if self._latch_exit(in_position):
                return
        if self._has_pending():
            return
        if not in_session:
            self._close_open_position()
            return
        if self._fixed_exit_hit(bar):
            self._close_open_position()
            return

        if signal is not None:
            self._handle_signal(signal, bar.close.as_double())
            return
        if session_started and self.config.trade_on_session_start and self._is_flat():
            side = OrderSide.BUY if fast_value > slow_value else OrderSide.SELL
            self._enter(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
        if self._has_pending():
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

    @staticmethod
    def _parse_session(session: str) -> tuple[int, int]:
        """Return session endpoints as UTC minutes after midnight."""
        parts = session.split("-")
        if len(parts) != 2 or any(len(part) != 4 or not part.isdigit() for part in parts):
            raise ValueError("entry_session must use HHMM-HHMM")
        hours = [int(part[:2]) for part in parts]
        minutes = [int(part[2:]) for part in parts]
        if any(hour > 23 for hour in hours) or any(minute > 59 for minute in minutes):
            raise ValueError("entry_session contains an invalid UTC time")
        return hours[0] * 60 + minutes[0], hours[1] * 60 + minutes[1]

    def _in_session(self, timestamp_ns: int) -> bool:
        moment = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=UTC)
        minute = moment.hour * 60 + moment.minute
        if self._session_start <= self._session_end:
            return self._session_start <= minute < self._session_end
        return minute >= self._session_start or minute < self._session_end

    @staticmethod
    def _cross_side(
        previous_fast: float,
        previous_slow: float,
        current_fast: float,
        current_slow: float,
    ) -> OrderSide | None:
        """Return the source signal direction for a completed bar."""
        if current_fast > current_slow and previous_fast <= previous_slow:
            return OrderSide.BUY
        if current_fast < current_slow and previous_fast >= previous_slow:
            return OrderSide.SELL
        return None

    def _advance_averages(self, close: float) -> tuple[OrderSide | None, float | None, float | None]:
        """Update both averages and return signal, fast value, and slow value."""
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        if not (self._fast_ma.initialized and self._slow_ma.initialized):
            return None, None, None
        fast_value = float(self._fast_ma.value)
        slow_value = float(self._slow_ma.value)
        signal = None
        if self._previous_fast is not None and self._previous_slow is not None:
            signal = self._cross_side(
                self._previous_fast,
                self._previous_slow,
                fast_value,
                slow_value,
            )
        self._previous_fast = fast_value
        self._previous_slow = slow_value
        return signal, fast_value, slow_value

    def _handle_signal(self, side: OrderSide, close: float) -> None:
        if self.config.fixed_tp_sl:
            if self._is_flat():
                self._enter(side, close)
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._close_open_position()
            self._deferred_entry = (side, close)
            return
        self._enter(side, close)

    def _fixed_exit_hit(self, bar: Bar) -> bool:
        if not self.config.fixed_tp_sl or self._fixed_entry_price is None:
            return False
        take_profit = float(self.config.fixed_take_profit)
        stop_loss = float(self.config.fixed_stop_loss)
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._fixed_entry_side == OrderSide.BUY:
            return low <= self._fixed_entry_price - stop_loss or high >= self._fixed_entry_price + take_profit
        return high >= self._fixed_entry_price + stop_loss or low <= self._fixed_entry_price - take_profit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _close_open_position(self) -> None:
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._fixed_entry_price = None
        self._fixed_entry_side = None

    def _enter(self, side: OrderSide, close: float) -> None:
        quantity = self._quantity(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        if self.config.fixed_tp_sl:
            self._fixed_entry_price = close
            self._fixed_entry_side = side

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._was_in_session = False
        self._fixed_entry_price = None
        self._fixed_entry_side = None
