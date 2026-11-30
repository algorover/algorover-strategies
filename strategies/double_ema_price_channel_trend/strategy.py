from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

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


class _PineEma:
    """Maintain an EMA with Pine Script's first-value seed behavior."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value = 0.0
        self.count = 0

    def update(self, value: float) -> None:
        if self.count == 0:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        self.count += 1

    def reset(self) -> None:
        self.value = 0.0
        self.count = 0


def price_channel_trend(
    *,
    fast_ema: float,
    medium_ema: float,
    channel_low_ema: float,
    channel_high_ema: float,
) -> int:
    """Return Pine's green, red, or neutral trend as 1, -1, or 0."""
    if fast_ema > medium_ema and channel_low_ema > medium_ema:
        return 1
    if fast_ema < medium_ema and channel_high_ema < medium_ema:
        return -1
    return 0


def entry_session_open(bar_open_ns: int) -> bool:
    """Return whether a UTC bar opens inside the source 00:00-16:00 session."""
    opened_at = datetime.fromtimestamp(bar_open_ns / 1_000_000_000, tz=timezone.utc)
    return 0 <= opened_at.hour < 16


def protective_exit_hit(
    *,
    high: float,
    low: float,
    entry_price: float,
    reference_close: float,
    is_long: bool,
    take_profit_fraction: float,
    stop_loss_fraction: float,
) -> bool:
    """Evaluate the active Pine profit/loss distances against a completed bar.

    Pine expresses both distances in ticks using the prior completed close.
    The equivalent price distances are therefore close times each fraction.
    """
    if min(high, low, entry_price, reference_close) <= 0.0 or high < low:
        return False
    profit_distance = reference_close * take_profit_fraction
    loss_distance = reference_close * stop_loss_fraction
    if is_long:
        return high >= entry_price + profit_distance or low <= entry_price - loss_distance
    return low <= entry_price - profit_distance or high >= entry_price + loss_distance


def decide_action(
    *,
    current_trend: int,
    previous_trend: int,
    in_session: bool,
    is_long: bool,
    is_short: bool,
    risk_hit: bool,
) -> str | None:
    """Return the source strategy action for one completed bar."""
    if is_long or is_short:
        if risk_hit or current_trend == 0 or not in_session:
            return "exit"
        return None
    if not in_session or previous_trend != 0:
        return None
    if current_trend == 1:
        return "enter_long"
    if current_trend == -1:
        return "enter_short"
    return None


STRATEGY_SLUG = "double-ema-price-channel-trend"


class DoubleEmaPriceChannelTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the double-EMA price-channel trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 34
    fast_ema_period: PositiveInt = 89
    medium_ema_period: PositiveInt = 200
    slow_ema_period: PositiveInt = 600
    take_profit_fraction: PositiveFloat = 0.0032
    stop_loss_fraction: PositiveFloat = 0.001
    warmup_days: PositiveInt = 26
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DoubleEmaPriceChannelTrend(Strategy):
    """Trade neutral-to-trend transitions in a double-EMA price channel.

    Entries follow the FMZ Pine source: a neutral-to-green transition opens
    long and a neutral-to-red transition opens short, only for bars opening
    from 00:00 through 15:59 UTC. Positions close in neutral or outside that
    session. The source trailing and ATR exits are commented out, so only its
    active percentage profit/loss exits are implemented.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (``order_fraction`` replaces the old free-balance
    ``notional_fraction``) and only while flat with nothing pending. The source
    percentage profit/loss exit (``stop_loss_fraction`` from the actual average entry)
    is the loss exit; when it fires, or a net position has no strategy position record,
    the strategy cancels open orders and keeps closing reduce-only until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, protective exit latch,
    positive lower bound on stop_loss_fraction.
    """

    def __init__(self, config: DoubleEmaPriceChannelTrendConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.fast_ema = _PineEma(config.fast_ema_period)
        self.medium_ema = _PineEma(config.medium_ema_period)
        self.slow_ema = _PineEma(config.slow_ema_period)
        self.channel_close_ema = _PineEma(config.channel_period)
        self.channel_low_ema = _PineEma(config.channel_period)
        self.channel_high_ema = _PineEma(config.channel_period)
        self._bars_seen = 0
        self._previous_trend = 0
        self._risk_reference_close = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.medium_ema_period:
            raise ValueError("fast_ema_period must be less than medium_ema_period")
        if self.config.medium_ema_period >= self.config.slow_ema_period:
            raise ValueError("medium_ema_period must be less than slow_ema_period")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= self.config.stop_loss_fraction < 1.0:
            raise ValueError("stop_loss_fraction must be at least 0.0001 and below 1")
        if self.config.take_profit_fraction >= 1.0:
            raise ValueError("take_profit_fraction must be below 1")
        required = self.config.bar_type.spec.timedelta * self.config.slow_ema_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            self._previous_trend = self._update_emas(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_trend = self._previous_trend
        current_trend = self._update_emas(bar)
        self._previous_trend = current_trend
        if self._bars_seen < self.config.slow_ema_period:
            return

        self._deferred_entry = None
        close = bar.close.as_double()
        if self._risk_guard(bar.high.as_double(), bar.low.as_double()):
            self._risk_reference_close = close
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        bar_open_ns = bar.ts_event - int(self.config.bar_type.spec.timedelta.total_seconds() * 1e9)
        in_session = entry_session_open(bar_open_ns)
        if self._has_pending_orders():
            if is_long or is_short:
                self._risk_reference_close = close
            return

        action = decide_action(
            current_trend=current_trend,
            previous_trend=previous_trend,
            in_session=in_session,
            is_long=is_long,
            is_short=is_short,
            risk_hit=False,
        )
        if action == "exit":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "enter_long":
            self._risk_reference_close = close
            self._open_when_flat(OrderSide.BUY, close)
        elif action == "enter_short":
            self._risk_reference_close = close
            self._open_when_flat(OrderSide.SELL, close)

        if is_long or is_short:
            self._risk_reference_close = close
        elif action is None:
            self._risk_reference_close = 0.0

    def _update_emas(self, bar: Bar) -> int:
        close = bar.close.as_double()
        self.fast_ema.update(close)
        self.medium_ema.update(close)
        self.slow_ema.update(close)
        self.channel_close_ema.update(close)
        self.channel_low_ema.update(bar.low.as_double())
        self.channel_high_ema.update(bar.high.as_double())
        self._bars_seen += 1
        return price_channel_trend(
            fast_ema=self.fast_ema.value,
            medium_ema=self.medium_ema.value,
            channel_low_ema=self.channel_low_ema.value,
            channel_high_ema=self.channel_high_ema.value,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _risk_guard(self, high: float, low: float) -> bool:
        """Apply the source profit/loss exit and exit latch; True while exiting."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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
        # Source profit/loss distances use the prior completed close as the tick base.
        return protective_exit_hit(
            high=high,
            low=low,
            entry_price=entry,
            reference_close=self._risk_reference_close or entry,
            is_long=is_long,
            take_profit_fraction=float(self.config.take_profit_fraction),
            stop_loss_fraction=float(self.config.stop_loss_fraction),
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open_when_flat(self, side: OrderSide, price: float) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending_orders():
            self._enter(side, price)
            return
        self._deferred_entry = (side, price)
        if not self._has_pending_orders():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _position_quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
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
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self.fast_ema.reset()
        self.medium_ema.reset()
        self.slow_ema.reset()
        self.channel_close_ema.reset()
        self.channel_low_ema.reset()
        self.channel_high_ema.reset()
        self._bars_seen = 0
        self._previous_trend = 0
        self._risk_reference_close = 0.0
        self._exit_pending = False
        self._deferred_entry = None
