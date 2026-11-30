from __future__ import annotations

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

STRATEGY_SLUG = "four-dema-multi-timeframe-trend"

_VALID_SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}


class _EmaState:
    """Incremental EMA with an SMA seed, matching the repository indicator convention."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._count = 0
        self._seed_sum = 0.0
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._count += 1
            self._seed_sum += value
            if self._count < self.period:
                return None
            self.value = self._seed_sum / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _DemaState:
    """Compute DEMA as twice the first EMA minus the EMA of that EMA."""

    def __init__(self, period: int) -> None:
        self._ema1 = _EmaState(period)
        self._ema2 = _EmaState(period)

    def update(self, value: float) -> float | None:
        ema1 = self._ema1.update(value)
        if ema1 is None:
            return None
        ema2 = self._ema2.update(ema1)
        if ema2 is None:
            return None
        return 2.0 * ema1 - ema2


def _bar_source(bar: Bar, source: str) -> float:
    """Return a Pine-compatible OHLC source value from one bar."""

    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    if source == "open":
        return open_price
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + 2.0 * close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    return close


def _ordered_signals(values: tuple[float, float, float, float]) -> tuple[bool, bool]:
    """Return strict ascending-speed and descending-speed DEMA order signals."""

    dema1, dema2, dema3, dema4 = values
    return dema1 > dema2 > dema3 > dema4, dema4 > dema3 > dema2 > dema1


def _crossed(current_left: float, current_right: float, previous_difference: float | None) -> bool:
    """Implement Pine ``cross`` in either direction, including equality at the prior bar."""

    if previous_difference is None:
        return False
    difference = current_left - current_right
    return (difference > 0.0 and previous_difference <= 0.0) or (
        difference < 0.0 and previous_difference >= 0.0
    )


class FourDemaMultiTimeframeTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 10
    medium_period: PositiveInt = 15
    long_period: PositiveInt = 21
    slow_period: PositiveInt = 30
    source_1: str = "close"
    source_2: str = "close"
    source_3: str = "close"
    source_4: str = "close"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6394
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class FourDemaMultiTimeframeTrend(Strategy):
    """Trade strict four-DEMA ordering and exit on any fast/medium DEMA cross.

    This ports FMZ strategy 442837. Signals use the source daily bars directly;
    the original title says multi-timeframe, but the Pine implementation does not
    request or aggregate any secondary timeframe.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot
    (replacing the legacy fixed ``trade_size``). A flip closes reduce-only
    first and opens the new side only once the strategy is flat with no
    working orders. The added ``stop_loss_pct`` loss exit (not in the source)
    is measured from the actual average fill on completed bars; a hit cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FourDemaMultiTimeframeTrendConfig) -> None:
        super().__init__(config)
        periods = (
            int(config.short_period),
            int(config.medium_period),
            int(config.long_period),
            int(config.slow_period),
        )
        if not periods[0] < periods[1] < periods[2] < periods[3]:
            raise ValueError("DEMA periods must be strictly increasing")
        sources = (config.source_1, config.source_2, config.source_3, config.source_4)
        invalid_sources = [source for source in sources if source not in _VALID_SOURCES]
        if invalid_sources:
            raise ValueError(f"Unsupported bar source: {invalid_sources[0]}")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sources = sources
        self._demas = tuple(_DemaState(period) for period in periods)
        self._previous_fast_medium_difference: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A flip that could not open before the next bar is stale.
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._advance(bar)
            self._run_exit_latch(is_long, is_short)
            return
        signals = self._advance(bar)
        if signals is None or self._has_pending():
            return
        long_signal, short_signal, cross_exit = signals
        close = bar.close.as_double()

        # Pine submits both named closes on a fast/medium cross. Entry resumes on
        # a later ordered bar because the same-bar close also targets the new ID.
        if cross_exit:
            if is_long or is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if long_signal and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool] | None:
        values: list[float | None] = []
        for dema, source in zip(self._demas, self._sources):
            value = dema.update(_bar_source(bar, source))
            values.append(value)
        if any(value is None for value in values):
            return None
        ready_values = [float(value) for value in values if value is not None]
        current = (ready_values[0], ready_values[1], ready_values[2], ready_values[3])
        long_signal, short_signal = _ordered_signals(current)
        cross_exit = _crossed(
            current[0],
            current[1],
            self._previous_fast_medium_difference,
        )
        self._previous_fast_medium_difference = current[0] - current[1]
        return long_signal, short_signal, cross_exit

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        c = self.config
        periods = (c.short_period, c.medium_period, c.long_period, c.slow_period)
        self._demas = tuple(_DemaState(int(period)) for period in periods)
        self._previous_fast_medium_difference = None
        self._pending_reversal = None
        self._exit_pending = False
