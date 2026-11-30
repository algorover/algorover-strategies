"""FMZ Ichimoku base-line reversal strategy on completed hourly bars."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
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

STRATEGY_SLUG = "ichimoku-moving-average-crossover"


_BODY_AVERAGE_PERIOD = 10


def ichimoku_base_line_signal(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    opens: Sequence[float],
    closes: Sequence[float],
    base_period: int,
    use_body_filter: bool,
    use_color_filter: bool,
) -> str | None:
    """Return the FMZ entry direction for the latest completed bar.

    The return value is ``"LONG"``, ``"SHORT"``, or ``None``. The source
    intentionally pairs a bearish candle with a long signal and a bullish
    candle with a short signal, so that direction is preserved here.
    """
    lengths = (len(highs), len(lows), len(opens), len(closes))
    required = max(base_period, _BODY_AVERAGE_PERIOD)
    if min(lengths) < required or len(set(lengths)) != 1:
        return None

    base_line = (
        max(highs[-base_period:]) + min(lows[-base_period:])
    ) / 2.0
    current_body = abs(closes[-1] - opens[-1])
    average_body = sum(
        abs(close - open_price)
        for open_price, close in zip(
            opens[-_BODY_AVERAGE_PERIOD:],
            closes[-_BODY_AVERAGE_PERIOD:],
            strict=True,
        )
    ) / _BODY_AVERAGE_PERIOD
    body_matches = not use_body_filter or current_body > average_body / 3.0
    bearish_matches = not use_color_filter or closes[-1] < opens[-1]
    bullish_matches = not use_color_filter or closes[-1] > opens[-1]

    if lows[-1] > base_line and bearish_matches and body_matches:
        return "LONG"
    if highs[-1] < base_line and bullish_matches and body_matches:
        return "SHORT"
    return None


class IchimokuMovingAverageCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ signal defaults with managed V3 sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    need_long: bool = True
    need_short: bool = True
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span_period: PositiveInt = 52
    use_body_filter: bool = True
    use_color_filter: bool = True
    from_year: PositiveInt = 1900
    from_month: PositiveInt = 1
    from_day: PositiveInt = 1
    to_year: PositiveInt = 2100
    to_month: PositiveInt = 12
    to_day: PositiveInt = 31
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class IchimokuMovingAverageCrossoverStrategy(Strategy):
    """Reverse positions when a filtered bar clears the Ichimoku base line.

    The conversion and lagging-span periods only affect plots in the source,
    while entries depend on the base line. The source defines no stop-loss or
    take-profit order; positions otherwise remain open until an opposite signal
    or the configured end timestamp.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuMovingAverageCrossoverStrategyConfig) -> None:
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
        history_size = max(config.base_period, _BODY_AVERAGE_PERIOD)
        self._bars: deque[Bar] = deque(maxlen=history_size)
        self._last_price: float | None = None
        self._date_exit_submitted = False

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return

        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        start_time = datetime(
            self.config.from_year,
            self.config.from_month,
            self.config.from_day,
            tzinfo=timezone.utc,
        )
        end_time = datetime(
            self.config.to_year,
            self.config.to_month,
            self.config.to_day,
            23,
            59,
            tzinfo=timezone.utc,
        )
        if bar_time > end_time:
            if not self._date_exit_submitted:
                self._date_exit_submitted = True
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if bar_time <= start_time or self._has_active_orders():
            return

        signal = ichimoku_base_line_signal(
            highs=[item.high.as_double() for item in self._bars],
            lows=[item.low.as_double() for item in self._bars],
            opens=[item.open.as_double() for item in self._bars],
            closes=[item.close.as_double() for item in self._bars],
            base_period=self.config.base_period,
            use_body_filter=self.config.use_body_filter,
            use_color_filter=self.config.use_color_filter,
        )
        if signal == "LONG" and self.config.need_long:
            self._handle_signal(OrderSide.BUY)
        elif signal == "SHORT" and self.config.need_short:
            self._handle_signal(OrderSide.SELL)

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
            if is_short and self._last_price is not None:
                self._reverse(side, self._last_price)
            elif not is_long and self._last_price is not None:
                self._enter(side, self._last_price)
            return
        if is_long and self._last_price is not None:
            self._reverse(side, self._last_price)
        elif not is_short and self._last_price is not None:
            self._enter(side, self._last_price)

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
        self._bars.clear()
        self._pending_reversal = None
        self._exit_pending = False
        self._last_price = None
        self._date_exit_submitted = False
