"""Completed-bar migration of FMZ strategy 449817."""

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-leading-span-b-breakout"


@dataclass(frozen=True)
class SignalState:
    """Return the long entry and close decisions for one completed bar."""

    enter_long: bool
    close_long: bool


def _span_b_at(
    highs: list[float],
    lows: list[float],
    *,
    end_index: int,
    period: int,
) -> float:
    """Return the source midpoint over a window ending at ``end_index``."""
    start_index = end_index - period + 1
    window_highs = highs[start_index : end_index + 1]
    window_lows = lows[start_index : end_index + 1]
    return (max(window_highs) + min(window_lows)) / 2.0


def calculate_signal(
    *,
    highs: list[float],
    lows: list[float],
    closes: list[float],
    lagging_span_2_periods: int,
    displacement: int,
) -> SignalState | None:
    """Return Pine-equivalent crossover signals for the latest completed bar.

    Pine indexes the unshifted Span B series by ``displacement``. The current
    comparison therefore uses the midpoint calculated that many bars ago,
    while the crossover comparison also needs its value one bar earlier.
    """
    required = lagging_span_2_periods + displacement + 1
    if (
        len(closes) < required
        or len(highs) != len(closes)
        or len(lows) != len(closes)
    ):
        return None

    current_end = len(closes) - 1 - displacement
    previous_end = current_end - 1
    current_span_b = _span_b_at(
        highs,
        lows,
        end_index=current_end,
        period=lagging_span_2_periods,
    )
    previous_span_b = _span_b_at(
        highs,
        lows,
        end_index=previous_end,
        period=lagging_span_2_periods,
    )
    previous_close = closes[-2]
    current_close = closes[-1]
    return SignalState(
        enter_long=previous_close <= previous_span_b and current_close > current_span_b,
        close_long=previous_close >= previous_span_b and current_close < current_span_b,
    )


class IchimokuLeadingSpanBBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ signal inputs plus managed sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    conversion_periods: PositiveInt = 9
    base_periods: PositiveInt = 26
    lagging_span_2_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023
    warmup_days: PositiveInt = 79


class IchimokuLeadingSpanBBreakoutStrategy(Strategy):
    """Open long above displaced Span B and close it below displaced Span B.

    Managed runtime contract (V3): one long-only netting position sized by the
    shared capital-fraction decision against the Runtime exposure snapshot (the
    legacy fixed 1 ETH maps to order_fraction 0.01860175). The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuLeadingSpanBBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []

    def on_start(self) -> None:
        """Load the instrument, request warm-up bars, and subscribe to daily bars."""
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        """Seed rolling values from completed historical bars without trading."""
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        """Evaluate the source crossover on one completed daily bar."""
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._append_bar(bar)
        signal = self._signal_state()
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if signal is None or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal.close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif signal.enter_long and not is_long and not is_short:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _signal_state(self) -> SignalState | None:
        """Evaluate the source crossover over the stored completed bars."""
        return calculate_signal(
            highs=self._highs,
            lows=self._lows,
            closes=self._closes,
            lagging_span_2_periods=self.config.lagging_span_2_periods,
            displacement=self.config.displacement,
        )

    def _append_bar(self, bar: Bar) -> None:
        """Append only the high, low, and close values used by Span B."""
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already has an open or in-flight order."""
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    # ------------------------------------------------------------ V3 openings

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
        """Cancel strategy orders, flatten its position, and unsubscribe from bars."""
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        """Clear all rolling price values."""
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._exit_pending = False
