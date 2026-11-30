"""T3-smoothed Ichimoku cloud oscillator using completed two-hour bars."""

from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-cloud-smooth-oscillator"


def oscillator_signal(
    *, conversion_line: float, displaced_lead_a: float, displaced_lead_b: float
) -> str | None:
    """Return the FMZ direction from the signed distance outside the cloud."""
    middle_line = (displaced_lead_a + displaced_lead_b) / 2.0
    cloud_height = displaced_lead_a - displaced_lead_b
    conversion_distance = conversion_line - middle_line
    threshold = abs(cloud_height) / 2.0
    if conversion_distance > threshold:
        cloud_distance = conversion_distance - threshold
    elif conversion_distance < -threshold:
        cloud_distance = conversion_distance - threshold
    else:
        cloud_distance = 0.0
    if cloud_distance > 0.0:
        return "LONG"
    if cloud_distance < 0.0:
        return "SHORT"
    return None


class _T3:
    """Maintain the six recursive EMA stages used by the Pine T3 function."""

    def __init__(self, period: int, factor: float = 0.7) -> None:
        self._alpha = 2.0 / (period + 1.0)
        self._stages: list[float | None] = [None] * 6
        self._c1 = -(factor**3)
        self._c2 = 3.0 * factor**2 + 3.0 * factor**3
        self._c3 = -6.0 * factor**2 - 3.0 * factor - 3.0 * factor**3
        self._c4 = 1.0 + 3.0 * factor + factor**3 + 3.0 * factor**2

    def update(self, value: float) -> float:
        """Update all EMA stages and return the current T3 value."""
        stage_input = value
        for index, previous in enumerate(self._stages):
            current = stage_input if previous is None else self._alpha * stage_input + (1.0 - self._alpha) * previous
            self._stages[index] = current
            stage_input = current
        e3, e4, e5, e6 = self._stages[2:6]
        assert e3 is not None and e4 is not None and e5 is not None and e6 is not None
        return self._c1 * e6 + self._c2 * e5 + self._c3 * e4 + self._c4 * e3


class IchimokuCloudSmoothOscillatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ numeric inputs and bar semantics."""

    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span_2_period: PositiveInt = 52
    pivot_period: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96
    warmup_days: PositiveInt = 29


class IchimokuCloudSmoothOscillator(Strategy):
    """Reverse with the sign of the FMZ T3-smoothed cloud oscillator.

    The source declares no stop-loss or take-profit. Its pivot input is retained
    for configuration compatibility even though the Pine source never uses it.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuCloudSmoothOscillatorConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._conversion_t3 = _T3(config.conversion_period)
        self._base_t3 = _T3(config.base_period)
        self._span_2_t3 = _T3(config.lagging_span_2_period)
        history_size = config.displacement + 1
        self._lead_a: deque[float] = deque(maxlen=history_size)
        self._lead_b: deque[float] = deque(maxlen=history_size)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._update_indicators(bar.close.as_double())
            self._run_exit_latch()
            return
        signal = self._update_indicators(bar.close.as_double())
        if signal is None:
            return
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ) or self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ):
            return
        price = bar.close.as_double()
        if signal == "LONG" and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self._reverse(OrderSide.BUY, price)
            else:
                self._enter(OrderSide.BUY, price)
        elif signal == "SHORT" and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._reverse(OrderSide.SELL, price)
            else:
                self._enter(OrderSide.SELL, price)

    def _update_indicators(self, close: float) -> str | None:
        """Update T3 series and return a signal once displaced values exist."""
        conversion = self._conversion_t3.update(close)
        base = self._base_t3.update(close)
        span_2 = self._span_2_t3.update(close)
        self._lead_a.append((conversion + base) / 2.0)
        self._lead_b.append(span_2)
        if len(self._lead_a) <= self.config.displacement:
            return None
        return oscillator_signal(
            conversion_line=conversion,
            displaced_lead_a=self._lead_a[0],
            displaced_lead_b=self._lead_b[0],
        )

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ V3 openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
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
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._conversion_t3 = _T3(self.config.conversion_period)
        self._base_t3 = _T3(self.config.base_period)
        self._span_2_t3 = _T3(self.config.lagging_span_2_period)
        self._lead_a.clear()
        self._lead_b.clear()
        self._pending_reversal = None
        self._exit_pending = False
