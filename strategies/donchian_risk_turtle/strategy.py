"""Risk-scaled Donchian stop-entry trend strategy."""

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


STRATEGY_SLUG = "donchian-risk-turtle"


def channel_levels(
    highs: list[float],
    lows: list[float],
    *,
    fast_period: int,
    slow_period: int,
) -> tuple[float, float, float] | None:
    """Return ``(slow_high, slow_low, fast_midpoint)`` for complete windows."""
    required = max(fast_period, slow_period)
    if len(highs) < required or len(lows) < required:
        return None
    fast_high = max(highs[-fast_period:])
    fast_low = min(lows[-fast_period:])
    slow_high = max(highs[-slow_period:])
    slow_low = min(lows[-slow_period:])
    return slow_high, slow_low, (fast_high + fast_low) / 2.0


def risk_coefficient(*, entry_price: float, stop_price: float, risk_percent: float) -> float:
    """Return the FMZ risk coefficient ``risk% / stop-distance%`` (0 when undefined).

    The source sized ``equity / close * coefficient``; the managed port applies the same
    coefficient as a bounded strategy_size_multiplier on the order budget.
    """
    if min(entry_price, stop_price, risk_percent) <= 0.0:
        return 0.0
    risk_distance_percent = abs((stop_price / entry_price - 1.0) * 100.0)
    if risk_distance_percent == 0.0:
        return 0.0
    return risk_percent / risk_distance_percent


class DonchianRiskTurtleConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    risk_percent: PositiveFloat = 2.0
    fast_channel_period: PositiveInt = 20
    slow_channel_period: PositiveInt = 50
    allow_long: bool = True
    allow_short: bool = True
    max_size_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.4
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DonchianRiskTurtle(Strategy):
    """Place Donchian stop entries and protect positions at the fast midpoint.

    While flat, one stop-market entry per allowed side rests at the slow-channel high
    (buy) and low (sell). Each leg is an exposure-increasing order sized by the shared
    managed capital-fraction decision: the budget ``initial_capital x leverage x
    order_fraction`` is scaled by the source risk coefficient ``risk_percent / stop
    distance %`` to the fast-channel midpoint, bounded to ``max_size_multiplier``. The
    second leg of the same bar counts the first leg's notional as reserved exposure, so
    at most two legs rest and ``order_fraction x max_size_multiplier x legs`` must fit the
    envelope. Stale legs are cancelled on each completed bar and replacements are only
    submitted once the cancellations are confirmed (``on_order_canceled``), never while
    old opening orders are still live.

    An open position is protected by a reduce-only stop-market at the fast midpoint,
    refreshed every bar. When a completed bar has already closed through that midpoint
    (a resting stop would be on the wrong side of the market), open orders are cancelled
    and the position is closed reduce-only through a latch that holds (no entries) until
    actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing with bounded risk
    multiplier, cancel-confirmed leg replacement and gap exit latch.
    """

    def __init__(self, config: DonchianRiskTurtleConfig) -> None:
        super().__init__(config)
        if config.fast_channel_period > config.slow_channel_period:
            raise ValueError("fast_channel_period must not exceed slow_channel_period")
        if config.risk_percent > 99.0:
            raise ValueError("risk_percent must not exceed 99")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        legs = max(1, int(config.allow_long) + int(config.allow_short))
        if config.order_fraction * config.max_size_multiplier * legs > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_size_multiplier x legs exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._highs: deque[float] = deque(maxlen=config.slow_channel_period)
        self._lows: deque[float] = deque(maxlen=config.slow_channel_period)
        self._exit_pending = False
        self._armed: tuple[float, float, float, float] | None = None

    def on_start(self) -> None:
        """Load warm-up bars before subscribing to the configured stream."""
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        """Warm the channel windows without submitting historical orders."""
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        """Refresh next-bar stop orders from the latest completed channel."""
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._append_bar(bar)
        # Armed entry levels belong to the bar that produced them only.
        self._armed = None
        levels = channel_levels(
            list(self._highs),
            list(self._lows),
            fast_period=self.config.fast_channel_period,
            slow_period=self.config.slow_channel_period,
        )
        if levels is None:
            return

        slow_high, slow_low, fast_midpoint = levels
        close = bar.close.as_double()
        instrument_id = self.config.instrument_id
        net_position = float(self.portfolio.net_position(instrument_id))
        gapped = (net_position > 0 and close <= fast_midpoint) or (
            net_position < 0 and close >= fast_midpoint
        )
        if self._exit_pending or gapped:
            if self._latch_exit(net_position != 0):
                return
            net_position = 0.0

        if net_position > 0:
            self.cancel_all_orders(instrument_id)
            if self.config.allow_long:
                self._submit_stop(
                    side=OrderSide.SELL,
                    quantity=abs(net_position),
                    trigger_price=fast_midpoint,
                )
            return
        if net_position < 0:
            self.cancel_all_orders(instrument_id)
            if self.config.allow_short:
                self._submit_stop(
                    side=OrderSide.BUY,
                    quantity=abs(net_position),
                    trigger_price=fast_midpoint,
                )
            return

        self._armed = (slow_high, slow_low, fast_midpoint, close)
        if self._has_pending():
            # Replace stale legs only after their cancellation is confirmed.
            self.cancel_all_orders(instrument_id)
            return
        self._submit_entries()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._armed is None:
            return
        if self._exit_pending or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self._has_pending():
            return
        self._submit_entries()

    def _submit_entries(self) -> None:
        """Submit one sized stop entry per allowed side; later legs count earlier ones."""
        if self._armed is None or self.instrument is None:
            return
        slow_high, slow_low, fast_midpoint, close = self._armed
        self._armed = None
        multiplier = float(self.instrument.multiplier)
        prior_legs: list[tuple[str, float]] = []
        for allowed, side, trigger in (
            (self.config.allow_long, OrderSide.BUY, slow_high),
            (self.config.allow_short, OrderSide.SELL, slow_low),
        ):
            if not allowed or trigger <= 0.0:
                continue
            size_multiplier = min(
                risk_coefficient(
                    entry_price=trigger,
                    stop_price=fast_midpoint,
                    risk_percent=float(self.config.risk_percent),
                ),
                float(self.config.max_size_multiplier),
            )
            if size_multiplier <= 0.0:
                continue
            quantity = self._qty(close, size_multiplier, tuple(prior_legs))
            if quantity is None:
                continue
            order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(trigger),
                reduce_only=False,
            )
            self.submit_order(order)
            prior_legs.append((str(order.client_order_id), float(quantity) * close * multiplier))

    def _qty(
        self,
        price: float,
        size_multiplier: float = 1.0,
        prior_legs: tuple[tuple[str, float], ...] = (),
    ):
        """Size one opening leg from the Runtime snapshot plus this bar's earlier legs.

        Earlier legs are excluded from the snapshot and added back explicitly at their
        submitted notional so a leg is counted exactly once whether or not the Runtime
        has already reserved it.
        """
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": reserved,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._armed = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _append_bar(self, bar: Bar) -> None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())

    def _submit_stop(
        self,
        side: OrderSide,
        quantity: float,
        trigger_price: float,
    ) -> None:
        """Submit one reduce-only protective stop for the actual position quantity."""
        if self.instrument is None or quantity <= 0.0 or trigger_price <= 0.0:
            return
        order_quantity = self.instrument.make_qty(quantity)
        if order_quantity.as_double() <= 0.0:
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=order_quantity,
            trigger_price=self.instrument.make_price(trigger_price),
            reduce_only=True,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        """Cancel entries and flatten any remaining position at shutdown."""
        self._armed = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        """Clear rolling channel state for a fresh run."""
        self._exit_pending = False
        self._armed = None
        self._highs.clear()
        self._lows.clear()
