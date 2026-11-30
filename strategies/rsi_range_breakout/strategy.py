from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-range-breakout"


class RSIRangeBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ RSI range breakout rules."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 3
    low_threshold: PositiveFloat = 35.0
    high_threshold: PositiveFloat = 80.0
    fast_smoothing: PositiveInt = 3
    slow_smoothing: PositiveInt = 5
    stop_loss_fraction: PositiveFloat = 0.026
    take_profit_ticks: PositiveInt = 300
    long_only: bool = True
    max_entries: PositiveInt = 10
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0734
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class _PineRsiSignalState:
    """Calculate Pine v4 RMA RSI and its two simple moving averages."""

    def __init__(
        self,
        rsi_period: int,
        low_threshold: float,
        high_threshold: float,
        fast_smoothing: int,
        slow_smoothing: int,
    ) -> None:
        self.rsi_period = rsi_period
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.fast_values: deque[float] = deque(maxlen=fast_smoothing)
        self.slow_values: deque[float] = deque(maxlen=slow_smoothing)
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.previous_close: float | None = None
        self.previous_slow: float | None = None

    def update(self, close: float) -> str | None:
        """Return ``BUY``, ``SELL``, or ``None`` after consuming one close."""

        rsi = self._update_rsi(close)
        if rsi is None:
            return None

        self.fast_values.append(rsi)
        self.slow_values.append(rsi)
        if len(self.fast_values) < self.fast_values.maxlen:
            return None
        if len(self.slow_values) < self.slow_values.maxlen:
            return None

        fast = sum(self.fast_values) / len(self.fast_values)
        slow = sum(self.slow_values) / len(self.slow_values)
        previous_slow = self.previous_slow
        self.previous_slow = slow
        if previous_slow is None:
            return None
        if fast < self.low_threshold and slow > previous_slow:
            return "BUY"
        if fast > self.high_threshold and slow < previous_slow:
            return "SELL"
        return None

    def _update_rsi(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.rsi_period:
                return None
            self.average_gain = sum(self.seed_gains) / self.rsi_period
            self.average_loss = sum(self.seed_losses) / self.rsi_period
        else:
            weight = self.rsi_period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.rsi_period
            self.average_loss = (self.average_loss * weight + loss) / self.rsi_period

        if self.average_loss == 0.0:
            return 100.0
        if self.average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self.average_gain / self.average_loss)

    def reset(self) -> None:
        self.fast_values.clear()
        self.slow_values.clear()
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.previous_close = None
        self.previous_slow = None


class RSIRangeBreakout(Strategy):
    """Trade the FMZ RSI range signals on completed hourly bars.

    Long entries carry the source percentage stop and tick profit target.

    Strategy Refactor V3: each pyramid leg (at most ``max_entries`` per cycle, as in the
    source) is a separate managed capital-fraction decision with the Runtime exposure
    snapshot, so filled legs count as current gross exposure (replacing the fixed
    ``trade_size`` of 1 contract). The static invariant ``order_fraction x max_entries <=
    max_total_exposure_fraction`` is validated. Every leg is a market entry with reduce-only
    venue stop/target children. The source short path had no exit at all, so ``long_only``
    must stay true. A long position without any working reduce-only stop (e.g. after a
    restart) or a net position without a strategy position record cancels orders and
    latches reduce-only closes until actually flat with nothing pending; no entry on that
    path. After a restart with an open position the cycle counter is set to
    ``max_entries`` because the legs already used are unknown.
    """

    def __init__(self, config: RSIRangeBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction * config.max_entries > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_fraction < 1.0:
            raise ValueError("stop_loss_fraction must be in [0.001, 1)")
        if not config.long_only:
            raise ValueError("long_only must be true: the source short path has no exit")
        self.instrument: Instrument | None = None
        self.signal_state = self._new_signal_state()
        self.entries_in_cycle = 0
        self._exit_pending = False
        self._live_bar_seen = False

    def _new_signal_state(self) -> _PineRsiSignalState:
        return _PineRsiSignalState(
            rsi_period=self.config.rsi_period,
            low_threshold=self.config.low_threshold,
            high_threshold=self.config.high_threshold,
            fast_smoothing=self.config.fast_smoothing,
            slow_smoothing=self.config.slow_smoothing,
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
            self.signal_state.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self.signal_state.update(bar.close.as_double())
        instrument_id = self.config.instrument_id
        has_position = self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(
            instrument_id,
        )
        if not self._live_bar_seen:
            self._live_bar_seen = True
            if has_position:
                # Restart: the legs already used in this cycle are unknown.
                self.entries_in_cycle = self.config.max_entries
        if self._exit_pending or (has_position and self._unprotected()):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if has_position:
                self.close_all_positions(instrument_id, reduce_only=True)
                return
            if self._has_pending():
                return
            self._exit_pending = False
        if signal is None:
            return
        if self.cache.orders_inflight(
            instrument_id=instrument_id,
            strategy_id=self.id,
        ):
            return

        has_open_orders = bool(
            self.cache.orders_open(
                instrument_id=instrument_id,
                strategy_id=self.id,
            ),
        )
        if not has_position and not has_open_orders:
            self.entries_in_cycle = 0
        if self.entries_in_cycle >= self.config.max_entries:
            return

        side = OrderSide.BUY if signal == "BUY" else OrderSide.SELL
        if side == OrderSide.SELL and self.config.long_only:
            return
        self._submit_entry(side, bar.close.as_double())

    def _unprotected(self) -> bool:
        """True when the position lacks a strategy record or any working reduce-only stop."""
        instrument_id = self.config.instrument_id
        if not self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id):
            return True
        for order in self.cache.orders(instrument_id=instrument_id, strategy_id=self.id):
            if (
                not order.is_closed
                and order.is_reduce_only
                and order.order_type == OrderType.STOP_MARKET
            ):
                return False
        return True

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, entry_price: float) -> None:
        assert self.instrument is not None
        if side != OrderSide.BUY:
            return
        quantity = self._qty(entry_price)
        if quantity is None:
            return
        tick_size = self.instrument.price_increment.as_double()
        take_profit = entry_price + self.config.take_profit_ticks * tick_size
        stop_loss = entry_price * (1.0 - self.config.stop_loss_fraction)
        try:
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                tp_price=self.instrument.make_price(take_profit),
                tp_post_only=False,
                sl_trigger_price=self.instrument.make_price(stop_loss),
            )
        except ValueError as exc:
            self.log.error(f"Unable to build RSI bracket prices: {exc}")
            return
        self.entries_in_cycle += 1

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
        self.signal_state.reset()
        self.entries_in_cycle = 0
        self._exit_pending = False
        self._live_bar_seen = False
