"""FMZ Ichimoku cloud reversal strategy on completed hourly bars."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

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

STRATEGY_SLUG = "ichimoku-kinko-hyo-trading-strategy"


_SIGNAL_DISPLACEMENT = 26


def _donchian_midpoint(
    highs: Sequence[float],
    lows: Sequence[float],
    end_index: int,
    period: int,
) -> float:
    """Return the midpoint of the highest high and lowest low in one window."""
    start_index = end_index - period + 1
    return (
        max(highs[start_index : end_index + 1])
        + min(lows[start_index : end_index + 1])
    ) / 2.0


def cloud_breakout_signal(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    conversion_period: int,
    base_period: int,
    span_b_period: int,
) -> str | None:
    """Return the FMZ breakout direction, or ``None`` when no cross occurs.

    The FMZ source indexes both cloud spans by a literal 26 bars. Its
    configurable displacement only affects plots, so signal evaluation keeps
    that literal offset for exact trading behavior.
    """
    required = max(conversion_period, base_period, span_b_period) + _SIGNAL_DISPLACEMENT + 1
    if len(highs) < required or len(lows) < required or len(closes) < required:
        return None

    current_index = len(closes) - 1
    cloud_index = current_index - _SIGNAL_DISPLACEMENT
    previous_cloud_index = cloud_index - 1

    def cloud_at(end_index: int) -> tuple[float, float]:
        conversion = _donchian_midpoint(
            highs,
            lows,
            end_index,
            conversion_period,
        )
        base = _donchian_midpoint(highs, lows, end_index, base_period)
        span_a = (conversion + base) / 2.0
        span_b = _donchian_midpoint(highs, lows, end_index, span_b_period)
        return max(span_a, span_b), min(span_a, span_b)

    cloud_top, cloud_bottom = cloud_at(cloud_index)
    previous_top, previous_bottom = cloud_at(previous_cloud_index)
    if closes[current_index] > cloud_top and closes[current_index - 1] < previous_top:
        return "LONG"
    if closes[current_index] < cloud_bottom and closes[current_index - 1] > previous_bottom:
        return "SHORT"
    return None


class IchimokuKinkoHyoTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    buy_only: bool = False
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    span_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    take_profit_pct: PositiveFloat = 3.5
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4


class IchimokuKinkoHyoTradingStrategy(Strategy):
    """Reverse on close crossings of the displaced Ichimoku cloud.

    The source's take-profit and stop-loss calls are commented out; the
    ``take_profit_pct`` input remains inert for source fidelity. With
    ``buy_only`` enabled, a short signal closes a long position instead of
    opening a short position.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (full-size
    ruling: order_fraction 1.0 inside a 1.0 envelope, so openings are rejected
    while current equity is below initial capital). A reversal closes
    reduce-only first and the queued side opens only once flat with no working
    orders. ``stop_loss_pct`` (previously an inert source input, now the V3 loss
    exit) is checked from the actual average fill on completed bars; a breach
    cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuKinkoHyoTradingStrategyConfig) -> None:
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
        history_size = (
            max(config.conversion_period, config.base_period, config.span_b_period)
            + _SIGNAL_DISPLACEMENT
            + 1
        )
        self._bars: deque[Bar] = deque(maxlen=history_size)
        self._pending_side: OrderSide | None = None
        self._last_price: float | None = None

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
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        self._last_price = bar.close.as_double()
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if self._has_active_orders():
            return

        signal = self._signal()
        if signal == "LONG":
            self._handle_signal(OrderSide.BUY)
        elif signal == "SHORT":
            self._handle_signal(OrderSide.SELL)

    def _signal(self) -> str | None:
        return cloud_breakout_signal(
            highs=[item.high.as_double() for item in self._bars],
            lows=[item.low.as_double() for item in self._bars],
            closes=[item.close.as_double() for item in self._bars],
            conversion_period=self.config.conversion_period,
            base_period=self.config.base_period,
            span_b_period=self.config.span_b_period,
        )

    def _has_active_orders(self) -> bool:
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

    def _handle_signal(self, side: OrderSide) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if side == OrderSide.BUY:
            if is_short:
                self._pending_side = OrderSide.BUY
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long and self._last_price is not None:
                self._enter(OrderSide.BUY, self._last_price)
            return

        if self.config.buy_only:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long:
            self._pending_side = OrderSide.SELL
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_short and self._last_price is not None:
            self._enter(OrderSide.SELL, self._last_price)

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
        self._pending_side = None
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
        """Release the latch, then submit a queued opposite entry once flat."""
        self._release_exit_latch_if_flat()
        self._try_pending_side()

    def on_order_canceled(self, event) -> None:
        self._try_pending_side()

    def _try_pending_side(self) -> None:
        if self._pending_side is None or self._last_price is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        side = self._pending_side
        self._pending_side = None
        self._enter(side, self._last_price)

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
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._pending_side = None
        self._last_price = None
        self._exit_pending = False
