"""Long-only Ichimoku strategy migrated from FMZ 426797."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ichimoku-trading-strategy"


def _donchian_midpoints(values_high: list[float], values_low: list[float], period: int) -> list[float | None]:
    """Return midpoint values matching Pine's average of highest and lowest."""
    result: list[float | None] = [None] * len(values_high)
    for index in range(period - 1, len(values_high)):
        start = index - period + 1
        result[index] = (max(values_high[start : index + 1]) + min(values_low[start : index + 1])) / 2.0
    return result


def required_bar_count(
    *,
    conversion_period: int,
    base_period: int,
    leading_span_b_period: int,
    displacement: int,
) -> int:
    """Return the minimum bars needed for every current and displaced value."""
    lagging_cloud = max(conversion_period, base_period, leading_span_b_period) + 2 * displacement + 1
    delayed_cross = max(base_period, leading_span_b_period) + displacement + 1
    return max(lagging_cloud, delayed_cross, displacement + 2)


def evaluate_signal(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    conversion_period: int,
    base_period: int,
    leading_span_b_period: int,
    displacement: int,
) -> tuple[bool, bool]:
    """Return ``(enter_long, close_long)`` for the latest completed bar."""
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("OHLC series must have equal lengths")
    if min(conversion_period, base_period, leading_span_b_period, displacement) < 1:
        raise ValueError("Ichimoku periods and displacement must be positive")
    required = required_bar_count(
        conversion_period=conversion_period,
        base_period=base_period,
        leading_span_b_period=leading_span_b_period,
        displacement=displacement,
    )
    if len(closes) < required:
        return False, False

    conversion = _donchian_midpoints(highs, lows, conversion_period)
    base = _donchian_midpoints(highs, lows, base_period)
    span_b = _donchian_midpoints(highs, lows, leading_span_b_period)
    span_a = [
        None if conversion_value is None or base_value is None else (conversion_value + base_value) / 2.0
        for conversion_value, base_value in zip(conversion, base)
    ]

    current_conversion = conversion[-1]
    current_base = base[-1]
    current_span_a = span_a[-1]
    current_span_b = span_b[-1]
    lag_index = len(closes) - 1 - (2 * displacement + 1)
    delayed_index = len(closes) - 1 - displacement
    previous_delayed_index = delayed_index - 1
    lag_span_a = span_a[lag_index]
    lag_span_b = span_b[lag_index]
    delayed_span_a = span_a[delayed_index]
    previous_delayed_span_a = span_a[previous_delayed_index]
    delayed_span_b = span_b[delayed_index]
    previous_delayed_span_b = span_b[previous_delayed_index]

    values = (
        current_conversion,
        current_base,
        current_span_a,
        current_span_b,
        lag_span_a,
        lag_span_b,
        delayed_span_a,
        previous_delayed_span_a,
        delayed_span_b,
        previous_delayed_span_b,
    )
    if any(value is None for value in values):
        return False, False

    enter_long = (
        current_conversion > current_base
        and closes[-1] > current_span_a
        and closes[-1] > current_span_b
        and current_span_a > current_span_b
        and closes[-1] > lag_span_a
        and closes[-1] > lag_span_b
        and closes[-1] > closes[-1 - displacement]
    )
    close_long = (
        (delayed_span_a > closes[-1] and previous_delayed_span_a <= closes[-2])
        or (delayed_span_b > closes[-1] and previous_delayed_span_b <= closes[-2])
        or closes[-1] < closes[-1 - displacement]
        or (current_base > closes[-1] and base[-2] <= closes[-2])
    )
    return enter_long, close_long


class IchimokuTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 20
    base_period: PositiveInt = 60
    leading_span_b_period: PositiveInt = 120
    displacement: PositiveInt = 30
    stoploss_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class IchimokuTradingStrategy(Strategy):
    """Enter long on full Ichimoku confirmation and close on source exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` 1.0 at leverage 1 replaces full-equity
    sizing). The source ``stoploss_percent`` input, previously unused by the port, is now
    the loss exit: a completed bar low at or below that percentage under the actual average
    entry price (rebuilt from ``avg_px_open`` every bar), or a net long without a strategy
    position record, cancels open orders and latches reduce-only closes until actually
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stoploss_percent loss exit
    and exit latch.
    """

    def __init__(self, config: IchimokuTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stoploss_percent < 100:
            raise ValueError("stoploss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        history_size = required_bar_count(
            conversion_period=int(config.conversion_period),
            base_period=int(config.base_period),
            leading_span_b_period=int(config.leading_span_b_period),
            displacement=int(config.displacement),
        )
        self._bars: deque[Bar] = deque(maxlen=history_size)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(is_long):
                return
            is_long = False
        if len(self._bars) < self._bars.maxlen or self._has_pending_orders():
            return

        bars = list(self._bars)
        enter_long, close_long = evaluate_signal(
            [item.high.as_double() for item in bars],
            [item.low.as_double() for item in bars],
            [item.close.as_double() for item in bars],
            conversion_period=int(self.config.conversion_period),
            base_period=int(self.config.base_period),
            leading_span_b_period=int(self.config.leading_span_b_period),
            displacement=int(self.config.displacement),
        )
        # Exit takes precedence because the FMZ script ends the bar flat when both blocks run.
        if close_long:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter_long(bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy still has open or in-flight orders."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        """Submit a market buy sized by the shared managed capital-fraction decision."""
        if self.instrument is None:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stoploss_percent))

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._exit_pending = False
