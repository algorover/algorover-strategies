from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "planb-rsi-tracking"


class WilderRsi:
    """Calculate RSI with Pine's Wilder moving-average initialization."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RSI length must be positive")
        self.length = length
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Return the current RSI after consuming one completed close."""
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
            if len(self.seed_gains) < self.length:
                return None
            self.average_gain = sum(self.seed_gains) / self.length
            self.average_loss = sum(self.seed_losses) / self.length
        else:
            self.average_gain = (
                self.average_gain * (self.length - 1) + gain
            ) / self.length
            self.average_loss = (
                self.average_loss * (self.length - 1) + loss
            ) / self.length
        if self.average_loss == 0.0:
            return 100.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class PlanBRsiSignal:
    """Reproduce the completed-bar Pine RSI entry conditions."""

    def __init__(
        self,
        *,
        rsi_length: int,
        lookback: int,
        sell_level: float,
        drop_level: float,
        buy_level: float,
        bounce_points: float,
    ) -> None:
        if lookback < 1:
            raise ValueError("RSI lookback must be positive")
        self.rsi = WilderRsi(rsi_length)
        self.previous_values: deque[float] = deque(maxlen=lookback)
        self.lookback = lookback
        self.sell_level = sell_level
        self.drop_level = drop_level
        self.buy_level = buy_level
        self.bounce_points = bounce_points

    def update_rsi(self, current_rsi: float) -> str | None:
        """Return LONG, SHORT, or None for an already calculated RSI value."""
        side: str | None = None
        if len(self.previous_values) == self.lookback:
            minimum = min(self.previous_values)
            maximum = max(self.previous_values)
            buy_signal = minimum < self.buy_level and current_rsi > minimum + self.bounce_points
            sell_signal = maximum > self.sell_level and current_rsi < self.drop_level
            # The Pine source places its sell entry after its buy entry.
            if buy_signal:
                side = "LONG"
            if sell_signal:
                side = "SHORT"
        self.previous_values.append(current_rsi)
        return side

    def update(self, close: float) -> str | None:
        """Return the source signal after consuming one completed close."""
        current_rsi = self.rsi.update(close)
        if current_rsi is None:
            return None
        return self.update_rsi(current_rsi)


class PlanBRsiTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 433434 source inputs and daily bar execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    rsi_length: PositiveInt = 14
    lookback: PositiveInt = 6
    sell_level: PositiveFloat = 90.0
    drop_level: PositiveFloat = 65.0
    buy_level: PositiveFloat = 50.0
    bounce_points: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 22
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0016


class PlanBRsiTrackingStrategy(Strategy):
    """Reverse a net position when the original daily RSI conditions fire.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``order_cash`` 1000 notional; order_fraction 0.001 x leverage 10 x initial_capital
    100000 = 1000). A reversal no longer doubles one order: it closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending. The source has no
    loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PlanBRsiTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> PlanBRsiSignal:
        """Return empty signal state for startup and engine resets."""
        return PlanBRsiSignal(
            rsi_length=self.config.rsi_length,
            lookback=self.config.lookback,
            sell_level=self.config.sell_level,
            drop_level=self.config.drop_level,
            buy_level=self.config.buy_level,
            bounce_points=self.config.bounce_points,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        side = self.signal.update(bar.close.as_double())
        if not allow_orders:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is not None and not self._has_pending_orders():
            self._trade(side, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already has an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _trade(self, side: str, close: float, *, is_long: bool, is_short: bool) -> None:
        """Open when flat; reverse by closing first and opening once flat."""
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        order_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        if is_long or is_short:
            self._flip(order_side, close)
        else:
            self._enter(order_side, close)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._order_quantity(price)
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _order_quantity(self, price: float):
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
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
