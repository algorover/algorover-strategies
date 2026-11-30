from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import PositionId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-bollinger-bands-dual"


PositionSide = Literal[-1, 0, 1]


class SourceBollingerBands:
    """Calculate Pine v4 SMA bands with population standard deviation."""

    def __init__(self, length: int, multiplier: float) -> None:
        if length < 2:
            raise ValueError("length must be at least two")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.length = length
        self.multiplier = multiplier
        self._values: deque[float] = deque(maxlen=length)
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None

    def update(self, value: float) -> None:
        self.previous_upper = self.upper
        self.previous_lower = self.lower
        self._values.append(value)
        if len(self._values) < self.length:
            return
        basis = sum(self._values) / self.length
        deviation = sqrt(sum((item - basis) ** 2 for item in self._values) / self.length)
        offset = self.multiplier * deviation
        self.upper = basis + offset
        self.lower = basis - offset

    def reset(self) -> None:
        self._values.clear()
        self.previous_upper = None
        self.previous_lower = None
        self.upper = None
        self.lower = None


def source_signals(
    *,
    previous_close: float,
    close: float,
    previous_low: float,
    low: float,
    previous_lower: float,
    lower: float,
    previous_upper: float,
    upper: float,
    previous_long_rsi: float,
    long_rsi: float,
    long_rsi_oversold: float,
    previous_short_rsi: float,
    short_rsi: float,
    short_rsi_overbought: float,
) -> tuple[bool, bool, bool, bool]:
    """Return source flags as long entry, short entry, long exit, short exit."""
    long_entry = (
        previous_long_rsi <= long_rsi_oversold
        and long_rsi > long_rsi_oversold
        and previous_close <= previous_lower
        and close > lower
    )
    short_entry = (
        previous_short_rsi >= short_rsi_overbought
        and short_rsi < short_rsi_overbought
        and previous_close >= previous_upper
        and close < upper
    )
    long_exit = previous_low >= previous_upper and low < upper
    short_exit = previous_low <= previous_lower and low > lower
    return long_entry, short_entry, long_exit, short_exit


class RsiBollingerBandsDualConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 435096."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_rsi_length: PositiveInt = 7
    long_rsi_oversold: float = 45.0
    short_rsi_length: PositiveInt = 14
    short_rsi_overbought: float = 65.0
    bb_length: PositiveInt = 100
    bb_multiplier: PositiveFloat = 2.1
    max_pyramiding: PositiveInt = 10
    warmup_days: PositiveInt = 5
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiBollingerBandsDualStrategy(Strategy):
    """Trade the source dual-RSI and Bollinger crossings on completed hourly bars.

    Strategy Refactor V3: each pyramid layer is one exposure-increasing order sized by the
    shared managed capital-fraction decision with the Runtime exposure snapshot (replacing
    the account-balance ``equity_fraction`` 1.0 at venue leverage 10: ``order_fraction``
    0.1 x leverage 10 per layer). Layers are one per bar after the previous order
    completed, so the snapshot counts every earlier layer; the source bound
    ``max_pyramiding`` must satisfy ``order_fraction x max_pyramiding <= envelope``. An
    opposite signal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending (the port reversed with one
    netting order). The source has no loss exit, so ``stop_loss_pct`` closes when a
    completed bar breaches that distance from the actual average entry. A position without
    layer state (restart) or strategy position record is closed. Risk exits latch until
    flat with nothing pending.
    """

    def __init__(self, config: RsiBollingerBandsDualConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_pyramiding > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramiding exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.bollinger = SourceBollingerBands(config.bb_length, config.bb_multiplier)
        self.long_rsi = RelativeStrengthIndex(config.long_rsi_length, ma_type=MovingAverageType.WILDER)
        self.short_rsi = RelativeStrengthIndex(config.short_rsi_length, ma_type=MovingAverageType.WILDER)
        self._previous_close: float | None = None
        self._previous_low: float | None = None
        self._previous_long_rsi: float | None = None
        self._previous_short_rsi: float | None = None
        self._layers = 0
        self._exit_pending = False
        self._close_orders: dict[PositionId, Order] = {}
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        previous_close = self._previous_close
        previous_low = self._previous_low
        previous_long_rsi = self._previous_long_rsi
        previous_short_rsi = self._previous_short_rsi

        self.bollinger.update(close)
        self.long_rsi.update_raw(close)
        self.short_rsi.update_raw(close)
        current_long_rsi = self.long_rsi.value * 100.0
        current_short_rsi = self.short_rsi.value * 100.0

        self._previous_close = close
        self._previous_low = low
        self._previous_long_rsi = current_long_rsi
        self._previous_short_rsi = current_short_rsi
        if (
            not allow_orders
            or previous_close is None
            or previous_low is None
            or previous_long_rsi is None
            or previous_short_rsi is None
            or self.bollinger.previous_lower is None
            or self.bollinger.previous_upper is None
            or self.bollinger.lower is None
            or self.bollinger.upper is None
            or not self.long_rsi.initialized
            or not self.short_rsi.initialized
        ):
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._current_side()
        # A position without layer state (e.g. after a restart) cannot be managed: close it.
        risk_hit = side != 0 and (
            self._layers == 0
            or self._risk_exit_hit(bar.high.as_double(), low, is_long=side == 1)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(side != 0):
                return

        long_entry, short_entry, long_exit, short_exit = source_signals(
            previous_close=previous_close,
            close=close,
            previous_low=previous_low,
            low=low,
            previous_lower=self.bollinger.previous_lower,
            lower=self.bollinger.lower,
            previous_upper=self.bollinger.previous_upper,
            upper=self.bollinger.upper,
            previous_long_rsi=previous_long_rsi,
            long_rsi=current_long_rsi,
            long_rsi_oversold=self.config.long_rsi_oversold,
            previous_short_rsi=previous_short_rsi,
            short_rsi=current_short_rsi,
            short_rsi_overbought=self.config.short_rsi_overbought,
        )
        if long_entry:
            self._submit_entry(1, close)
        elif short_entry:
            self._submit_entry(-1, close)
        if long_exit and self._current_side() == 1:
            self._close_source_position()
        if short_exit and self._current_side() == -1:
            self._close_source_position()

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_entry(self, target: PositionSide, close: float) -> None:
        """Add one source layer, open when flat, or close first to reverse."""
        if self._has_pending():
            return
        current_side = self._current_side()
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if current_side == target:
            if self._layers >= self.config.max_pyramiding:
                return
            if self._enter(side, close):
                self._layers += 1
        elif current_side == 0:
            if self._enter(side, close):
                self._layers = 1
        else:
            self._flip(side, close)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self._request_close()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._layers = 0
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        if self._enter(side, price):
            self._layers = 1

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on completed bars."""
        entry = self._average_entry()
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
        self._layers = 0
        self._cancel_entry_orders()
        if in_position:
            self._request_close()
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        self._refresh_close_orders()
        return bool(
            self._close_orders
            or self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _refresh_close_orders(self) -> None:
        for position_id, submitted in list(self._close_orders.items()):
            order = self.cache.order(submitted.client_order_id) or submitted
            if not order.is_closed:
                continue
            if order.last_trade_id is not None:
                position = self.cache.position(position_id)
                if position is not None and position.is_open and order.last_trade_id not in position.trade_ids:
                    # The order may be terminal before the last fill reaches the position.
                    continue
            del self._close_orders[position_id]

    def _request_close(self) -> None:
        self._refresh_close_orders()
        for position in self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            if position.id in self._close_orders:
                continue
            for order in self.cache.orders_for_position(position.id):
                if order.strategy_id == self.id and order.is_reduce_only and not order.is_closed:
                    self._close_orders[position.id] = order
                    break
            else:
                close = self.order_factory.market(
                    instrument_id=position.instrument_id,
                    order_side=Order.closing_side(position.side),
                    quantity=position.quantity,
                    reduce_only=True,
                )
                self._close_orders[position.id] = close
                self.submit_order(close, position_id=position.id)

    def _cancel_entry_orders(self) -> None:
        instrument_id = self.config.instrument_id
        orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        orders += self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        seen = set()
        for order in orders:
            if order.is_reduce_only or order.is_pending_cancel or order.client_order_id in seen:
                continue
            seen.add(order.client_order_id)
            self.cancel_order(order)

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

    def _close_source_position(self) -> None:
        self._request_close()
        self._layers = 0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._cancel_entry_orders()
        self._request_close()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.long_rsi.reset()
        self.short_rsi.reset()
        self._previous_close = None
        self._previous_low = None
        self._previous_long_rsi = None
        self._previous_short_rsi = None
        self._layers = 0
        self._exit_pending = False
        self._close_orders.clear()
        self._deferred_entry = None
