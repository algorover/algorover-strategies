from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-trend-atr-grid-long"
# The source arms exactly three grid levels (close - k*grid_size, k=1..3).
GRID_LEVELS = 3
# Float tolerance for the static leg-budget invariant.
_ENVELOPE_TOLERANCE = 1e-9


@dataclass
class _GridLeg:
    entry_price: float
    exit_price: float
    quantity: float


class EmaTrendAtrGridLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 12
    trend_ema_length: PositiveInt = 169
    atr_ema_length: PositiveInt = 30
    atr_grid_mult: PositiveFloat = 1.0
    max_grid_legs: PositiveInt = 3
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    # One grid leg = initial_capital x leverage x order_fraction; the legacy
    # fixed 1000 USD leg (``leg_notional_usd``) at 100000 USDT and 1x is 0.01.
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.036


class EmaTrendAtrGridLong(Strategy):
    """EMA-trend gated ATR grid long with shared stop and per-leg take-profit.

    FMZ index 5454 (趋势追踪网格策略Trend-Following-Grid-Strategy.md). Executable
    Pine: long-only when ``ema12 >= ema169``; arm three limit legs at
    ``close - k*grid_size`` (k=1..3), shared stop at ``close - 5*grid_size``,
    take-profit one grid above each entry; ``strategy.close_all`` on stop;
    disarm grid when ``close >= price_exit1``. ``grid_size = atr(ema(tr,30)) * X_ATR``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Bar lows/highs approximate
    Pine limit/stop fills.

    Managed runtime contract (same-event grid in one netting long position):
    every leg is one shared capital-fraction decision
    (``initial_capital x leverage x order_fraction``) against the Runtime
    exposure snapshot. The source bounds the grid to three levels and
    ``max_grid_legs``; ``order_fraction x min(max_grid_legs, 3)`` must fit the
    measured envelope. When several levels are touched on one bar, legs already
    submitted on that bar are added to the reserved exposure exactly once (only
    the part the snapshot does not yet show as position or open order). Leg
    state is committed from actual fills, not at submission; leg take-profits
    are reduce-only and never exceed the actual position. The shared stop and
    any position without recorded legs (e.g. after a restart, where the ATR
    grid cannot be rebuilt) cancel orders and latch reduce-only closes until
    actually flat.
    """

    def __init__(self, config: EmaTrendAtrGridLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if (
            config.order_fraction * min(int(config.max_grid_legs), GRID_LEVELS)
            > config.max_total_exposure_fraction + _ENVELOPE_TOLERANCE
        ):
            raise ValueError("order_fraction x grid legs exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._ema_trend = ExponentialMovingAverage(int(config.trend_ema_length))
        self._atr_ema = ExponentialMovingAverage(int(config.atr_ema_length))
        self._prev_close: float | None = None
        self._grid_active = False
        self._stop_price = 0.0
        self._exit1_price = 0.0
        self._pending_entries: list[tuple[float, float]] = []
        self._legs: list[_GridLeg] = []
        self._pending_legs: dict = {}
        self._exit_pending = False
        self._event_baseline: float | None = None
        self._event_submitted_notional = 0.0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        self._event_baseline = None
        self._event_submitted_notional = 0.0
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        orphan = (is_long or is_short) and not self._legs and not self._pending_legs
        stop_hit = is_long and bool(self._legs) and close <= self._stop_price
        if self._exit_pending or is_short or orphan or stop_hit:
            self._run_exit_latch(is_long, is_short)
            return
        if state is None or self._has_pending():
            return

        if self._legs:
            remaining: list[_GridLeg] = []
            position_qty = self._position_quantity()
            for leg in self._legs:
                if high >= leg.exit_price:
                    quantity = min(leg.quantity, position_qty)
                    position_qty -= quantity
                    self._reduce(OrderSide.SELL, quantity)
                else:
                    remaining.append(leg)
            self._legs = remaining
            if not self._legs:
                self._pending_entries.clear()

        if self._grid_active and close >= self._exit1_price:
            self._grid_active = False

        if state["arm_grid"]:
            self._arm_grid(close, state["grid_size"])
        elif self._grid_active and self._pending_entries:
            still_pending: list[tuple[float, float]] = []
            for entry_price, exit_price in self._pending_entries:
                if low <= entry_price and self._leg_count() < int(self.config.max_grid_legs):
                    self._enter_leg(entry_price, exit_price, close)
                else:
                    still_pending.append((entry_price, exit_price))
            self._pending_entries = still_pending

    def _arm_grid(self, close: float, grid_size: float) -> None:
        self._grid_active = True
        self._stop_price = close - grid_size * 5.0
        self._pending_entries = []
        for level in range(1, GRID_LEVELS + 1):
            entry = close - grid_size * level
            exit_price = entry + grid_size
            self._pending_entries.append((entry, exit_price))
        self._exit1_price = self._pending_entries[0][1]

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        if prev_close is not None:
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            self._atr_ema.update_raw(tr)
        self._ema_fast.update_raw(close)
        self._ema_trend.update_raw(close)
        self._prev_close = close
        if not (
            self._ema_fast.initialized
            and self._ema_trend.initialized
            and self._atr_ema.initialized
        ):
            return None
        grid_size = float(self._atr_ema.value) * float(self.config.atr_grid_mult)
        uptrend = float(self._ema_fast.value) >= float(self._ema_trend.value)
        if not trade:
            return None
        arm = uptrend and not self._grid_active and not self._legs
        return {"arm_grid": arm, "grid_size": grid_size}

    # ------------------------------------------------------------ leg state

    def _leg_count(self) -> int:
        """Filled legs plus submitted legs that have no fill yet."""
        unfilled = sum(1 for leg in self._pending_legs.values() if leg.quantity <= 0.0)
        return len(self._legs) + unfilled

    def _enter_leg(self, entry_price: float, exit_price: float, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        leg = _GridLeg(entry_price, exit_price, 0.0)
        self._pending_legs[order.client_order_id] = leg
        self.submit_order(order)
        if order.client_order_id not in self._pending_legs and not any(item is leg for item in self._legs):
            return False  # denied or rejected synchronously: nothing to reserve
        self._event_submitted_notional += (
            float(quantity) * price * float(self.instrument.multiplier)
        )
        return True

    def on_order_filled(self, event) -> None:
        leg = self._pending_legs.get(event.client_order_id)
        if leg is None:
            return
        if leg.quantity <= 0.0:
            self._legs.append(leg)
        leg.quantity += float(event.last_qty)
        order = self.cache.order(event.client_order_id)
        if order is None or order.is_closed:
            self._pending_legs.pop(event.client_order_id, None)

    def _drop_pending_leg(self, event) -> None:
        # Any filled part is already a committed leg; an unfilled leg never existed.
        self._pending_legs.pop(event.client_order_id, None)

    def on_order_denied(self, event) -> None:
        self._drop_pending_leg(event)

    def on_order_rejected(self, event) -> None:
        self._drop_pending_leg(event)

    def on_order_canceled(self, event) -> None:
        self._drop_pending_leg(event)

    def on_order_expired(self, event) -> None:
        self._drop_pending_leg(event)

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _position_quantity(self) -> float:
        return sum(abs(float(p.quantity)) for p in self._open_positions())

    # ------------------------------------------------------------ exits

    def _reduce(self, side: OrderSide, quantity: float) -> None:
        assert self.instrument is not None
        if quantity <= 0.0:
            return
        try:
            qty = self.instrument.make_qty(quantity, round_down=True)
        except ValueError:
            return
        if qty.as_double() <= 0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Disarm the grid; cancel orders and close reduce-only until flat with no orders."""
        self._exit_pending = True
        self._grid_active = False
        self._legs.clear()
        self._pending_legs.clear()
        self._pending_entries.clear()
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    # --------------------------------------------------------------- sizing

    def _qty(self, price: float) -> Quantity | None:
        """Size one grid leg; same-bar legs the snapshot cannot see yet are reserved once."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            seen = snapshot.current_gross_exposure + snapshot.reserved_open_order_exposure
            baseline = getattr(self, "_event_baseline", None)
            unseen = 0.0
            if baseline is None:
                if hasattr(self, "_event_baseline"):
                    self._event_baseline = seen
            else:
                submitted = getattr(self, "_event_submitted_notional", 0.0)
                unseen = max(0.0, submitted - max(0.0, seen - baseline))
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure + unseen,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure + unseen,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    # --------------------------------------------------------------- lifecycle

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_trend.reset()
        self._atr_ema.reset()
        self._prev_close = None
        self._grid_active = False
        self._stop_price = 0.0
        self._exit1_price = 0.0
        self._pending_entries.clear()
        self._legs.clear()
        self._pending_legs.clear()
        self._exit_pending = False
        self._event_baseline = None
        self._event_submitted_notional = 0.0
