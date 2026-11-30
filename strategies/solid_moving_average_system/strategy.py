from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineSmma:
    """Calculate a Pine v4 SMMA seeded with a full-length SMA."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, source: float) -> float | None:
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
            return self.value
        self.value = (self.value * (self.length - 1) + source) / self.length
        return self.value


class _PineEma:
    """Calculate a Pine v4 EMA seeded with a full-length SMA."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, source: float) -> float | None:
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * source + (1.0 - alpha) * self.value
        return self.value


def _aligned_signal(
    close: float,
    smma_1: float | None,
    smma_2: float | None,
    smma_3: float | None,
    smma_4: float | None,
    ema: float | None,
) -> tuple[bool, bool]:
    """Return the source strategy's strict bullish and bearish alignments."""

    values = (smma_1, smma_2, smma_3, smma_4, ema)
    if any(value is None for value in values):
        return False, False
    assert smma_1 is not None
    assert smma_2 is not None
    assert smma_3 is not None
    assert smma_4 is not None
    assert ema is not None
    long_signal = close > smma_1 > smma_2 > smma_3 > smma_4 > ema
    short_signal = close < smma_1 < smma_2 < smma_3 < smma_4 < ema
    return long_signal, short_signal


def _in_london_session(bar_open_minute: int) -> bool:
    """Match the Pine session window 03:00 through 10:45."""

    return 3 * 60 <= bar_open_minute < 10 * 60 + 45


STRATEGY_SLUG = "solid-moving-average-system"


class SolidMovingAverageSystemConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smma_length_1: PositiveInt = 3
    smma_length_2: PositiveInt = 6
    smma_length_3: PositiveInt = 9
    smma_length_4: PositiveInt = 50
    ema_length: PositiveInt = 200
    take_profit_ticks: PositiveInt = 300
    stop_loss_ticks: PositiveInt = 300
    risk_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0015
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0018


class SolidMovingAverageSystem(Strategy):
    """Trade strict five-average alignment and flatten outside London hours.

    The source computes risk-based sizing but submits a fixed quantity of one,
    so ``risk_percent`` is retained as an inert source input. Profit and loss
    distances are measured in instrument ticks, matching Pine's ``strategy.exit``
    semantics.

    Managed runtime (Strategy Refactor V3): the legacy fixed one-unit quantity is
    replaced by ``order_fraction`` of ``initial_capital x leverage`` through the shared
    capital-fraction decision with the Runtime exposure snapshot. Resting take-profit
    and stop exits are reduce-only and sized from the actual entry fill. An opposite
    alignment while positioned flattens first and opens only after
    ``on_position_closed`` proves the account flat with nothing pending. A completed-bar
    backup of the tick stop from ``avg_px_open`` (also covering a restart without
    resting exits) latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SolidMovingAverageSystemConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._smma_1 = _PineSmma(int(config.smma_length_1))
        self._smma_2 = _PineSmma(int(config.smma_length_2))
        self._smma_3 = _PineSmma(int(config.smma_length_3))
        self._smma_4 = _PineSmma(int(config.smma_length_4))
        self._ema = _PineEma(int(config.ema_length))
        self._entry_order_ids: set = set()
        self._exit_order_ids: set = set()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_signal, short_signal = self._advance(bar)
        if not self._bar_is_in_session(bar):
            self._flatten()
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Flatten the opposite position first; open only once actually flat.
            self._flatten()
            self._deferred_entry = (side, close)
            return
        self._submit_entry(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._flatten()
        if in_position:
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Backup of the source tick stop from the actual average fill (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        distance = int(self.config.stop_loss_ticks) * self.instrument.price_increment.as_double()
        if is_long:
            return low <= self.instrument.make_price(entry - distance).as_double()
        return high >= self.instrument.make_price(entry + distance).as_double()

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_order_filled(self, event) -> None:
        if event.client_order_id in self._entry_order_ids:
            self._entry_order_ids.discard(event.client_order_id)
            self._submit_exits(event.order_side, event.last_px.as_double(), event.last_qty)
            return
        if event.client_order_id in self._exit_order_ids:
            self._exit_order_ids.discard(event.client_order_id)
            self.cancel_all_orders(self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0
        return _aligned_signal(
            close,
            self._smma_1.update(hl2),
            self._smma_2.update(hl2),
            self._smma_3.update(hl2),
            self._smma_4.update(close),
            self._ema.update(close),
        )

    @staticmethod
    def _bar_is_in_session(bar: Bar) -> bool:
        seconds = int(bar.ts_event) // 1_000_000_000
        bar_close_minute = (seconds // 60) % (24 * 60)
        bar_open_minute = (bar_close_minute - 60) % (24 * 60)
        return _in_london_session(bar_open_minute)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def _submit_exits(self, entry_side: OrderSide, entry_price: float, quantity) -> None:
        """Reduce-only exits sized from the actual entry fill, never from entry sizing."""
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        profit_distance = int(self.config.take_profit_ticks) * tick_size
        loss_distance = int(self.config.stop_loss_ticks) * tick_size
        exit_side = OrderSide.SELL if entry_side == OrderSide.BUY else OrderSide.BUY
        direction = 1.0 if entry_side == OrderSide.BUY else -1.0
        take_profit = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=self.instrument.make_price(entry_price + direction * profit_distance),
            reduce_only=True,
        )
        stop_loss = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(entry_price - direction * loss_distance),
            reduce_only=True,
        )
        self._exit_order_ids.update((take_profit.client_order_id, stop_loss.client_order_id))
        self.submit_order(take_profit)
        self.submit_order(stop_loss)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _flatten(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self._entry_order_ids.clear()
        self._exit_order_ids.clear()
        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._flatten()
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._smma_1 = _PineSmma(int(self.config.smma_length_1))
        self._smma_2 = _PineSmma(int(self.config.smma_length_2))
        self._smma_3 = _PineSmma(int(self.config.smma_length_3))
        self._smma_4 = _PineSmma(int(self.config.smma_length_4))
        self._ema = _PineEma(int(self.config.ema_length))
        self._entry_order_ids.clear()
        self._exit_order_ids.clear()
        self._exit_pending = False
        self._deferred_entry = None
