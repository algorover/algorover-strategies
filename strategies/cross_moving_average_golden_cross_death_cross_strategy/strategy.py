"""FMZ Ichimoku trend strategy using completed daily bars."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Iterable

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


def source_signals(
    *,
    open_price: float,
    close_price: float,
    tenkan: float,
    senkou_span_a: float,
    senkou_span_b: float,
    previous_bullish_kumo: bool,
    previous_bearish_kumo: bool,
    above_chikou: bool = True,
    below_chikou: bool = True,
) -> tuple[bool, bool]:
    """Return the source entry and exit booleans as ``(go_long, exit_long)``."""
    bullish_kumo = senkou_span_a > senkou_span_b
    bearish_kumo = senkou_span_a < senkou_span_b
    above_tenkan = min(open_price, close_price) > tenkan
    below_tenkan = max(open_price, close_price) < tenkan
    above_kumo = min(open_price, close_price) > senkou_span_a
    below_kumo = max(open_price, close_price) < senkou_span_b

    bullish_trend = above_tenkan and above_kumo and bullish_kumo
    bearish_trend = below_tenkan and below_kumo and bearish_kumo
    buy_cross = (
        close_price > open_price
        and close_price > senkou_span_a
        and open_price < senkou_span_a
    )
    buy_twist = bullish_kumo and previous_bearish_kumo
    sell_cross = (
        close_price < open_price
        and close_price < senkou_span_b
        and open_price > senkou_span_b
    )
    sell_twist = bearish_kumo and previous_bullish_kumo
    return (
        below_chikou and bullish_trend and (buy_cross or buy_twist),
        above_chikou and bearish_trend and (sell_cross or sell_twist),
    )


def chikou_position(closes: Iterable[float], offset: int) -> tuple[bool, bool] | None:
    """Return Pine-compatible ``(above, below)`` comparisons for Chikou."""
    values = list(closes)
    required = 2 * offset + 2
    if len(values) < required:
        return None
    last_value = values[-offset - 2]
    chikou_value = values[-2 * offset - 2]
    return last_value > chikou_value, last_value < chikou_value


def cooldown_allows_entry(recent_entries: Iterable[bool], cooldown_period: int) -> bool:
    """Return whether no accepted entry occurred in the source cooldown window."""
    if cooldown_period <= 0:
        return True
    entries = list(recent_entries)
    return not any(entries[-cooldown_period:])


class _DonchianMidpoint:
    """Maintain a bounded high-low window and return its midpoint when ready."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        """Add one completed bar and return its current Donchian midpoint."""
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0


class CrossMovingAverageGoldenCrossDeathCrossStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving all representable FMZ strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_span_b_period: PositiveInt = 52
    offset: PositiveInt = 26
    cooldown_period: int = 5
    use_chikou: bool = False
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.11
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 54


class CrossMovingAverageGoldenCrossDeathCrossStrategy(Strategy):
    """Enter long on confirmed bullish cloud signals and close on bearish ones.

    The FMZ source is long-only and disables its Chikou comparison by default.
    Managed sizing and a holding-time limit bound the Runtime integration;
    cloud signal calculations remain unchanged.
    """

    def __init__(
        self, config: CrossMovingAverageGoldenCrossDeathCrossStrategyConfig
    ) -> None:
        super().__init__(config)
        if config.cooldown_period < 0:
            raise ValueError("cooldown_period must be non-negative")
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
        if self._holding_limit_reached():
            return
        if signal is None:
            return
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ) or self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ):
            return
        if signal == "ENTER_LONG" and not self.portfolio.is_net_long(
            self.config.instrument_id
        ):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter_long(bar.close.as_double())
        elif signal == "EXIT_LONG" and self.portfolio.is_net_long(
            self.config.instrument_id
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_signal(self, bar: Bar) -> str | None:
        """Update source series and return an actionable lifecycle event."""
        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close_price)

        tenkan = self._tenkan.update(high, low)
        kijun = self._kijun.update(high, low)
        senkou_span_b = self._senkou_span_b.update(high, low)
        if None in (tenkan, kijun, senkou_span_b):
            self._accepted_entries.append(False)
            return None
        assert tenkan is not None and kijun is not None and senkou_span_b is not None
        senkou_span_a = (tenkan + kijun) / 2.0
        bullish_kumo = senkou_span_a > senkou_span_b
        bearish_kumo = senkou_span_a < senkou_span_b

        above_chikou = True
        below_chikou = True
        if self.config.use_chikou:
            chikou = chikou_position(self._closes, self.config.offset)
            if chikou is None:
                self._previous_bullish_kumo = bullish_kumo
                self._previous_bearish_kumo = bearish_kumo
                self._accepted_entries.append(False)
                return None
            above_chikou, below_chikou = chikou

        go_long, exit_long = source_signals(
            open_price=open_price,
            close_price=close_price,
            tenkan=tenkan,
            senkou_span_a=senkou_span_a,
            senkou_span_b=senkou_span_b,
            previous_bullish_kumo=self._previous_bullish_kumo,
            previous_bearish_kumo=self._previous_bearish_kumo,
            above_chikou=above_chikou,
            below_chikou=below_chikou,
        )
        accepted_entry = go_long and cooldown_allows_entry(
            self._accepted_entries, self.config.cooldown_period
        )
        self._accepted_entries.append(accepted_entry)
        self._previous_bullish_kumo = bullish_kumo
        self._previous_bearish_kumo = bearish_kumo
        if accepted_entry:
            return "ENTER_LONG"
        if exit_long:
            return "EXIT_LONG"
        return None

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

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
                strategy_slug="cross-moving-average-golden-cross-death-cross-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cross-moving-average-golden-cross-death-cross-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def _reset_state(self) -> None:
        """Recreate all rolling state used by the Pine series expressions."""
        self._held_bars = 0
        self._tenkan = _DonchianMidpoint(self.config.tenkan_period)
        self._kijun = _DonchianMidpoint(self.config.kijun_period)
        self._senkou_span_b = _DonchianMidpoint(self.config.senkou_span_b_period)
        self._closes: deque[float] = deque(maxlen=2 * self.config.offset + 2)
        self._accepted_entries: deque[bool] = deque(
            maxlen=max(self.config.cooldown_period, 1)
        )
        self._previous_bullish_kumo = False
        self._previous_bearish_kumo = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._reset_state()
