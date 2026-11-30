from __future__ import annotations

from collections import deque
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

STRATEGY_SLUG = "ichimoku-cloud-trend-following-strategy"


class _DonchianMidpoint:
    """Track the midpoint of the rolling highest high and lowest low."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


@dataclass(frozen=True)
class _SignalState:
    """Return the entry and trailing-line exits for one completed bar."""

    enter_long: bool
    enter_short: bool
    exit_long_conversion: bool
    exit_short_conversion: bool
    exit_long_base: bool
    exit_short_base: bool


def _signal_decision(
    *,
    close: float,
    conversion: float,
    previous_conversion: float,
    base: float,
    previous_base: float,
    delayed_span1: float,
    delayed_span2: float,
) -> _SignalState:
    """Translate the Pine conditions without adding confirmation filters."""

    support = delayed_span1 > delayed_span2
    resistance = delayed_span1 < delayed_span2
    return _SignalState(
        enter_long=(
            close > delayed_span1
            and close > delayed_span2
            and previous_conversion <= previous_base
            and conversion > base
            and close > conversion
            and support
        ),
        enter_short=(
            close < delayed_span1
            and close < delayed_span2
            and previous_conversion >= previous_base
            and conversion < base
            and close < conversion
            and resistance
        ),
        exit_long_conversion=close < conversion,
        exit_short_conversion=close > conversion,
        exit_long_base=close < base,
        exit_short_base=close > base,
    )


class _IchimokuSignals:
    """Evaluate the source series, including its displacement-minus-one index."""

    def __init__(
        self,
        conversion_period: int,
        base_period: int,
        leading_span_b_period: int,
        displacement: int,
    ) -> None:
        self._conversion = _DonchianMidpoint(conversion_period)
        self._base = _DonchianMidpoint(base_period)
        self._span2 = _DonchianMidpoint(leading_span_b_period)
        self._span1_history: deque[float] = deque(maxlen=displacement)
        self._span2_history: deque[float] = deque(maxlen=displacement)
        self._previous_conversion: float | None = None
        self._previous_base: float | None = None

    def update(self, high: float, low: float, close: float) -> _SignalState | None:
        conversion = self._conversion.update(high, low)
        base = self._base.update(high, low)
        span2 = self._span2.update(high, low)
        if conversion is None or base is None or span2 is None:
            return None

        self._span1_history.append((conversion + base) / 2.0)
        self._span2_history.append(span2)
        previous_conversion = self._previous_conversion
        previous_base = self._previous_base
        self._previous_conversion = conversion
        self._previous_base = base
        if (
            len(self._span1_history) < self._span1_history.maxlen
            or previous_conversion is None
            or previous_base is None
        ):
            return None

        # With maxlen=displacement, index zero is Pine [displacement - 1].
        return _signal_decision(
            close=close,
            conversion=conversion,
            previous_conversion=previous_conversion,
            base=base,
            previous_base=previous_base,
            delayed_span1=self._span1_history[0],
            delayed_span2=self._span2_history[0],
        )

    def reset(self) -> None:
        self._conversion.reset()
        self._base.reset()
        self._span2.reset()
        self._span1_history.clear()
        self._span2_history.clear()
        self._previous_conversion = None
        self._previous_base = None


class IchimokuCloudTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    leading_span_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    trail_line: str = "ConversionLine"
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.99
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4


class IchimokuCloudTrendFollowingStrategy(Strategy):
    """Trade Ichimoku crosses filtered by the source's delayed cloud.

    Entries reverse an opposite position. Exits follow either the current
    conversion line or current base line, matching the source option.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuCloudTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.trail_line not in {"ConversionLine", "BaseLine"}:
            raise ValueError("trail_line must be ConversionLine or BaseLine")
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
        self.signal_bar_type = config.bar_type
        self._signals = _IchimokuSignals(
            conversion_period=int(config.conversion_period),
            base_period=int(config.base_period),
            leading_span_b_period=int(config.leading_span_b_period),
            displacement=int(config.displacement),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._advance(bar)
            self._run_exit_latch()
            return
        signal = self._advance(bar)
        if signal is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        exit_long, exit_short = self._trail_exits(signal)

        if is_long:
            if signal.enter_short:
                self._reverse(OrderSide.SELL, close)
            elif exit_long:
                self._close_position()
        elif is_short:
            if signal.enter_long:
                self._reverse(OrderSide.BUY, close)
            elif exit_short:
                self._close_position()
        elif signal.enter_long:
            self._enter(OrderSide.BUY, close)
        elif signal.enter_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> _SignalState | None:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _trail_exits(self, signal: _SignalState) -> tuple[bool, bool]:
        if self.config.trail_line == "ConversionLine":
            return signal.exit_long_conversion, signal.exit_short_conversion
        return signal.exit_long_base, signal.exit_short_base

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        quantity = self._quantity(price)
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

    def _quantity(self, price: float) -> Quantity | None:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._pending_reversal = None
        self._exit_pending = False
