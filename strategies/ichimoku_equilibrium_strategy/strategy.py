"""FMZ Ichimoku Equilibrium strategy using completed hourly bars."""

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

STRATEGY_SLUG = "ichimoku-equilibrium-strategy"


def source_position(
    *,
    close: float,
    displaced_senkou_a: float,
    senkou_b: float,
    previous_position: int,
    reverse: bool,
) -> int:
    """Return the persistent Pine position signal after optional reversal."""
    if close < displaced_senkou_a:
        position = -1
    elif close > senkou_b:
        position = 1
    else:
        position = previous_position

    return -position if reverse else position


class _DonchianMidpoint:
    """Maintain a high-low window and return its midpoint when fully ready."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        """Add one completed bar and return the current midpoint or None."""
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0


class _LaggedSeries:
    """Preserve bar-aligned optional values for Pine-style history access."""

    def __init__(self, lag: int) -> None:
        self._lag = lag
        self._values: deque[float | None] = deque(maxlen=lag + 1)

    def update(self, value: float | None) -> float | None:
        """Append the current value and return the value exactly lag bars ago."""
        self._values.append(value)
        if len(self._values) <= self._lag:
            return None
        return self._values[0]


class IchimokuEquilibriumStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span2_period: PositiveInt = 52
    displacement: PositiveInt = 26
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0643
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.079
    warmup_days: PositiveInt = 4


class IchimokuEquilibriumStrategy(Strategy):
    """Reverse between long and short according to the persistent FMZ signal.

    The source uses Pine history indexing for both cloud lines. Optional values
    are retained per bar so the displacement remains aligned during warm-up.
    The source defines neither stop-loss nor take-profit behavior.

    Managed runtime contract (V3): the legacy fixed 0.01 BTC order is mapped to
    ``order_fraction`` and every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes
    reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuEquilibriumStrategyConfig) -> None:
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
        self._reset_state()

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        signal = self._update_signal(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if signal == 0:
            return
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ) or self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ):
            return

        close = bar.close.as_double()
        if signal == 1 and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signal == -1 and not self.portfolio.is_net_short(
            self.config.instrument_id
        ):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _update_signal(self, bar: Bar) -> int:
        """Update source series and return -1, 0, or 1 as the target side."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        tenkan = self._tenkan.update(high, low)
        kijun = self._kijun.update(high, low)
        senkou_a = self._senkou_a.update(high, low)
        displaced_senkou_a = self._senkou_a_history.update(senkou_a)
        displaced_tenkan = self._tenkan_history.update(tenkan)
        displaced_kijun = self._kijun_history.update(kijun)

        if (
            displaced_senkou_a is None
            or displaced_tenkan is None
            or displaced_kijun is None
        ):
            return 0

        senkou_b = (displaced_tenkan + displaced_kijun) / 2.0
        raw_position = source_position(
            close=close,
            displaced_senkou_a=displaced_senkou_a,
            senkou_b=senkou_b,
            previous_position=self._source_position,
            reverse=False,
        )
        self._source_position = raw_position
        return -raw_position if self.config.reverse else raw_position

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

    def _reverse(self, side: OrderSide, price: float, *, close: bool = True) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        if close:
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

    def _reset_state(self) -> None:
        """Recreate rolling windows, lagged series, and the persistent signal."""
        self._tenkan = _DonchianMidpoint(self.config.conversion_period)
        self._kijun = _DonchianMidpoint(self.config.base_period)
        self._senkou_a = _DonchianMidpoint(self.config.lagging_span2_period)
        self._senkou_a_history = _LaggedSeries(self.config.displacement)
        self._tenkan_history = _LaggedSeries(self.config.base_period)
        self._kijun_history = _LaggedSeries(self.config.base_period)
        self._source_position = 0
        self._pending_reversal = None
        self._exit_pending = False

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._reset_state()
