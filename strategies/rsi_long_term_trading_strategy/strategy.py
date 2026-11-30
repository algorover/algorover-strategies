from __future__ import annotations

from collections import deque
from datetime import timedelta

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
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "rsi-long-term-trading-strategy"


class WilderAverage:
    """Track Pine's RMA seed and recursive updates."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineRsi:
    """Calculate Pine-compatible RSI from a stream of source values."""

    def __init__(self, length: int) -> None:
        self.previous: float | None = None
        self.gains = WilderAverage(length)
        self.losses = WilderAverage(length)

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        average_gain = self.gains.update(max(change, 0.0))
        average_loss = self.losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


class RsiLongTermSignal:
    """Convert completed bars into the source's repeated LONG or SHORT entries."""

    def __init__(
        self,
        *,
        rsi_source_sum_length: int,
        rsi_length: int,
        body_sum_length: int,
        body_scale: float,
        long_sum_threshold: float,
        long_current_body_max: float,
        down_lookback_start: int,
        down_lookback_end: int,
        down_move_threshold: float,
        short_sum_threshold: float,
        short_rsi_threshold: float,
    ) -> None:
        if rsi_source_sum_length < 1 or rsi_length < 1 or body_sum_length < 1:
            raise ValueError("Indicator lengths must be positive")
        if down_lookback_start < 0 or down_lookback_end < down_lookback_start:
            raise ValueError("Down-move lookback range is invalid")
        self.rsi_source_sum_length = rsi_source_sum_length
        self.rsi_length = rsi_length
        self.body_sum_length = body_sum_length
        self.body_scale = body_scale
        self.long_sum_threshold = long_sum_threshold
        self.long_current_body_max = long_current_body_max
        self.down_lookback_start = down_lookback_start
        self.down_lookback_end = down_lookback_end
        self.down_move_threshold = down_move_threshold
        self.short_sum_threshold = short_sum_threshold
        self.short_rsi_threshold = short_rsi_threshold
        self.opens: deque[float] = deque(maxlen=rsi_source_sum_length)
        self.closes: deque[float] = deque(maxlen=rsi_source_sum_length)
        self.bodies: deque[float] = deque(maxlen=max(body_sum_length, down_lookback_end + 1))
        self.rsi = PineRsi(rsi_length)

    def update(self, *, open_price: float, close_price: float) -> str | None:
        """Return the source signal after appending one completed bar."""
        body = (close_price - open_price) * self.body_scale
        self.opens.append(open_price)
        self.closes.append(close_price)
        self.bodies.append(body)

        rsi_value = None
        if len(self.closes) == self.rsi_source_sum_length:
            rsi_source = sum(self.closes) + sum(self.opens)
            rsi_value = self.rsi.update(rsi_source)

        if len(self.bodies) >= self.body_sum_length:
            recent_sum = sum(list(self.bodies)[-self.body_sum_length :])
            if recent_sum > self.long_sum_threshold and body < self.long_current_body_max:
                return "LONG"

            if len(self.bodies) > self.down_lookback_end:
                down_move = sum(
                    self.bodies[-(offset + 1)]
                    for offset in range(self.down_lookback_start, self.down_lookback_end + 1)
                )
                if (
                    recent_sum < self.short_sum_threshold
                    and down_move < self.down_move_threshold
                    and rsi_value is not None
                    and rsi_value > self.short_rsi_threshold
                ):
                    return "SHORT"
        return None


class RsiLongTermTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 427512 daily RSI long-term strategy configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    rsi_source_sum_length: PositiveInt = 20
    rsi_length: PositiveInt = 20
    body_sum_length: PositiveInt = 3
    body_scale: PositiveFloat = 100000.0
    long_sum_threshold: float = 350.0
    long_current_body_max: float = 35.0
    down_lookback_start: PositiveInt = 4
    down_lookback_end: PositiveInt = 6
    down_move_threshold: float = -400.0
    short_sum_threshold: float = -200.0
    short_rsi_threshold: PositiveFloat = 30.1
    max_intraday_loss_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 55
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0024


class RsiLongTermTradingStrategy(Strategy):
    """Trade FMZ 427512 signals without adding the source's commented-out loss rule.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The fixed 1 ETH ``quantity`` (doubled on a
      net reversal) is replaced by the shared capital-fraction decision against the
      Runtime exposure snapshot (``order_fraction`` 0.001860175 = 1 ETH x 1860.175
      median close / (100000 x 10)). A reversal closes reduce-only first and opens the
      new side only in ``on_position_closed`` once flat with no pending orders. Added
      ``stop_loss_pct`` from the actual average entry on completed bars with a
      persistent exit latch; a position without a strategy position record (restart)
      is closed through the latch.
    """

    def __init__(self, config: RsiLongTermTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= float(config.max_intraday_loss_pct) < 100.0:
            raise ValueError("max_intraday_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self._stopping = False

    def _new_signal(self) -> RsiLongTermSignal:
        """Return fresh indicator state for startup and engine resets."""
        return RsiLongTermSignal(
            rsi_source_sum_length=self.config.rsi_source_sum_length,
            rsi_length=self.config.rsi_length,
            body_sum_length=self.config.body_sum_length,
            body_scale=self.config.body_scale,
            long_sum_threshold=self.config.long_sum_threshold,
            long_current_body_max=self.config.long_current_body_max,
            down_lookback_start=self.config.down_lookback_start,
            down_lookback_end=self.config.down_lookback_end,
            down_move_threshold=self.config.down_move_threshold,
            short_sum_threshold=self.config.short_sum_threshold,
            short_rsi_threshold=self.config.short_rsi_threshold,
        )

    def on_start(self) -> None:
        self._stopping = False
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
            self._signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        side = self._signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry_side = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None or self._has_pending():
            return
        # Same-side signals are ignored; a reversal closes first and opens when flat.
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        order_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        self._set_position(order_side, bar.close.as_double(), opposite_open=is_long or is_short)

    def _signal(self, bar: Bar) -> str | None:
        return self.signal.update(
            open_price=bar.open.as_double(),
            close_price=bar.close.as_double(),
        )

    def _set_position(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        """Close any opposite position first; open only once flat (see on_position_closed)."""
        if opposite_open:
            self._pending_entry_side = side
            self._pending_entry_price = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Submit a deferred flip only after the prior position is flat."""
        if self._stopping or self._pending_entry_side is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        self._pending_entry_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._pending_entry_price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
        """
        self._exit_pending = True
        self._pending_entry_side = None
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
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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
        self._stopping = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
        self._pending_entry_side = None
        self._pending_entry_price = 0.0
        self._stopping = False
