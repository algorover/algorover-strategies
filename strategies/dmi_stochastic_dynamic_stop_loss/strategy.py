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
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


class _WilderAverage:
    """Pine-compatible running moving average seeded by a simple average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value = 0.0
        self.initialized = False

    def update(self, value: float) -> None:
        if not self.initialized:
            self._seed.append(value)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
                self.initialized = True
            return
        self.value = (self.value * (self._period - 1) + value) / self._period

    def reset(self) -> None:
        self._seed.clear()
        self.value = 0.0
        self.initialized = False


class _Dmi:
    """Directional movement values matching ``ta.dmi(length, length)``."""

    def __init__(self, period: int) -> None:
        self._tr = _WilderAverage(period)
        self._plus_dm = _WilderAverage(period)
        self._minus_dm = _WilderAverage(period)
        self._adx = _WilderAverage(period)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.di_plus = 0.0
        self.di_minus = 0.0
        self.adx = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            # Pine true range uses high-low when no previous close is available.
            self._tr.update(high - low)
            self._plus_dm.update(0.0)
            self._minus_dm.update(0.0)
            self._set_previous(high, low, close)
            return
        up = high - self._previous_high  # type: ignore[operator]
        down = self._previous_low - low  # type: ignore[operator]
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        self._tr.update(true_range)
        self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
        self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
        self._set_previous(high, low, close)
        if not (self._tr.initialized and self._plus_dm.initialized and self._minus_dm.initialized):
            return
        if self._tr.value <= 0.0:
            self.di_plus = 0.0
            self.di_minus = 0.0
        else:
            self.di_plus = 100.0 * self._plus_dm.value / self._tr.value
            self.di_minus = 100.0 * self._minus_dm.value / self._tr.value
        denominator = self.di_plus + self.di_minus
        dx = 0.0 if denominator <= 0.0 else 100.0 * abs(self.di_plus - self.di_minus) / denominator
        self._adx.update(dx)
        if self._adx.initialized:
            self.adx = self._adx.value
            self.initialized = True

    def _set_previous(self, high: float, low: float, close: float) -> None:
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.di_plus = 0.0
        self.di_minus = 0.0
        self.adx = 0.0
        self.initialized = False


STRATEGY_SLUG = "dmi-stochastic-dynamic-stop-loss"


class DmiStochasticDynamicStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dmi_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    stochastic_k_length: PositiveInt = 14
    # Retained for source/configuration compatibility; the Pine signal never reads it.
    stochastic_d_length: PositiveInt = 3
    warmup_days: PositiveInt = 42
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.40


class DmiStochasticDynamicStopLoss(Strategy):
    """DMI and Stochastic entries with source-compatible global-extreme stops.

    FMZ index 436634 uses daily bars. Its ``stochastic_d_length`` input is
    retained for configuration compatibility but is not referenced by the Pine
    signal. The source updates extrema from the first processed bar and never
    resets them after entry, so the same lifecycle is preserved here.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot; a
    reversal closes reduce-only first and opens only once the strategy is flat
    with no working orders. Stops and exits always use the actual position.
    """

    def __init__(self, config: DmiStochasticDynamicStopLossConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dmi = _Dmi(int(config.dmi_length))
        self._highs: deque[float] = deque(maxlen=int(config.stochastic_k_length))
        self._lows: deque[float] = deque(maxlen=int(config.stochastic_k_length))
        self._lowest_close: float | None = None
        self._highest_close: float | None = None
        self._entry_order_id: ClientOrderId | None = None
        self._stop_order = None
        self._stop_level: float | None = None
        self._pending_reversal: tuple[OrderSide, float, float | None] | None = None
        self._exit_pending = False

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
        signals = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        self._sync_entry_state()
        if self._exit_pending or self._protection_breached(bar, is_long, is_short):
            self._exit_pending = True
            self._cancel_stop()
            self.cancel_all_orders(instrument_id)
            if is_long or is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_open_orders():
                self._exit_pending = False
                self._stop_level = None
            return
        self._restore_missing_stop(is_long, is_short)
        if signals is None or self._has_pending():
            return
        long_signal, short_signal = signals
        close = bar.close.as_double()
        if long_signal:
            if is_long:
                self._replace_existing_stop(self._lowest_close)
            elif is_short:
                self._reverse(OrderSide.BUY, close, self._lowest_close)
            else:
                self._cancel_stop()
                self._enter(OrderSide.BUY, close, self._lowest_close)
        elif short_signal:
            if is_short:
                self._replace_existing_stop(self._highest_close)
            elif is_long:
                self._reverse(OrderSide.SELL, close, self._highest_close)
            else:
                self._cancel_stop()
                self._enter(OrderSide.SELL, close, self._highest_close)

    # ------------------------------------------------------------------ events

    def on_position_opened(self, event) -> None:
        self._sync_entry_stop()

    def on_position_changed(self, event) -> None:
        self._sync_entry_stop()

    def on_position_closed(self, event) -> None:
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ---------------------------------------------------------------- signals

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        return self._advance_values(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _advance_values(self, *, high: float, low: float, close: float) -> tuple[bool, bool] | None:
        self._lowest_close = close if self._lowest_close is None else min(self._lowest_close, close)
        self._highest_close = close if self._highest_close is None else max(self._highest_close, close)
        self._highs.append(high)
        self._lows.append(low)
        self._dmi.update(high, low, close)
        if not self._dmi.initialized or len(self._highs) < self._highs.maxlen:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        stochastic_k = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        return self._signals(
            self._dmi.di_plus,
            self._dmi.di_minus,
            self._dmi.adx,
            stochastic_k,
            float(self.config.adx_threshold),
        )

    @staticmethod
    def _signals(
        di_plus: float,
        di_minus: float,
        adx: float,
        stochastic_k: float,
        adx_threshold: float,
    ) -> tuple[bool, bool]:
        """Return ``(long_signal, short_signal)`` for one completed source bar."""
        long_signal = di_plus > di_minus and adx > adx_threshold and stochastic_k < 20.0
        short_signal = di_minus > di_plus and adx > adx_threshold and stochastic_k > 80.0
        return long_signal, short_signal

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_open_orders(self) -> bool:
        return bool(self._open_orders())

    def _has_pending(self) -> bool:
        """Any working order other than the current protective stop blocks new decisions."""
        return any(order is not self._stop_order for order in self._open_orders())

    def _entry_pending(self) -> bool:
        if self._entry_order_id is None:
            return False
        order = self.cache.order(self._entry_order_id)
        return order is not None and not order.is_closed

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _position_quantity(self) -> Quantity | None:
        positions = self._open_positions()
        if not positions:
            return None
        if len(positions) == 1:
            return positions[0].quantity
        assert self.instrument is not None
        return self.instrument.make_qty(sum(float(p.quantity) for p in positions))

    def _sync_entry_state(self) -> None:
        """Clear an entry that ended (filled, rejected, denied, canceled) and protect any fill."""
        if self._entry_order_id is not None and not self._entry_pending():
            self._sync_entry_stop()
            self._entry_order_id = None

    # ------------------------------------------------------------ risk exits

    def _protection_breached(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        """Close when the stop level was crossed but the position is still open.

        The venue stop normally closes first. This bar-close check covers a stop
        that was rejected, canceled, never placed, or did not trigger, and an
        open position with no known stop level (for example after restart).
        """
        if not (is_long or is_short) or self._entry_pending():
            return False
        level = self._stop_level
        if level is None:
            return True
        if is_long:
            return bar.low.as_double() <= level
        return bar.high.as_double() >= level

    def _restore_missing_stop(self, is_long: bool, is_short: bool) -> None:
        if not (is_long or is_short) or self._entry_pending() or self._stop_level is None:
            return
        if self._stop_order is not None and not self._stop_order.is_closed:
            return
        self._place_stop_for_position()

    def _sync_entry_stop(self) -> None:
        """Size the protective stop from the actual position after entry fills."""
        if self._entry_order_id is None:
            return
        self._place_stop_for_position()
        if not self._entry_pending():
            self._entry_order_id = None

    def _replace_existing_stop(self, stop_price: float | None) -> None:
        if stop_price is None:
            return
        self._stop_level = stop_price
        self._place_stop_for_position()

    def _place_stop_for_position(self) -> None:
        # Cache positions are updated before position events reach the strategy.
        quantity = self._position_quantity()
        if quantity is None or self._stop_level is None:
            return
        side = OrderSide.SELL if self._open_positions()[0].is_long else OrderSide.BUY
        self._cancel_stop()
        self._submit_stop(side, quantity, self._stop_level)

    def _submit_stop(self, side: OrderSide, quantity: Quantity, stop_price: float | None) -> None:
        if self.instrument is None or stop_price is None:
            return
        try:
            trigger_price = self.instrument.make_price(stop_price)
        except ValueError:
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=True,
        )
        self._stop_order = order
        self.submit_order(order)

    def _cancel_stop(self) -> None:
        if self._stop_order is not None and not self._stop_order.is_closed:
            self.cancel_order(self._stop_order)
        self._stop_order = None

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float, stop_price: float | None) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        if stop_price is None:
            return
        self._cancel_stop()
        self._pending_reversal = (side, price, stop_price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_open_orders():
            return
        self._pending_reversal = None
        side, price, stop_price = pending
        self._enter(side, price, stop_price)

    def _enter(self, side: OrderSide, price: float, stop_price: float | None) -> None:
        if stop_price is None:
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self._stop_level = stop_price
        self.submit_order(order)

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

    # --------------------------------------------------------------- lifecycle

    def on_stop(self) -> None:
        self._pending_reversal = None
        self._cancel_stop()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._dmi.reset()
        self._highs.clear()
        self._lows.clear()
        self._lowest_close = None
        self._highest_close = None
        self._entry_order_id = None
        self._stop_order = None
        self._stop_level = None
        self._pending_reversal = None
        self._exit_pending = False
