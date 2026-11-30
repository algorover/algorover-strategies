from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


TAKE_PROFIT_BODY_MULTIPLIER = 65.0
STRATEGY_SLUG = "dual-atr-trailing-stop"


class PineRma:
    """Calculate Pine Script RMA with an SMA seed and recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed_values: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the initialized RMA when available."""
        if self.value is None:
            self.seed_values.append(value)
            if len(self.seed_values) < self.period:
                return None
            self.value = sum(self.seed_values) / self.period
            self.seed_values.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineAtr:
    """Reproduce Pine Script ATR from completed OHLC bars."""

    def __init__(self, period: int) -> None:
        self.rma = PineRma(period)
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Consume one bar and return ATR after its warm-up completes."""
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        return self.rma.update(true_range)


def update_trail(
    source: float,
    previous_source: float | None,
    atr: float,
    multiplier: float,
    previous_trail: float | None,
) -> float:
    """Return the next recursive trail using the source branch order."""
    prior = previous_trail if previous_trail is not None else 0.0
    distance = atr * multiplier
    if previous_source is not None and source > prior and previous_source > prior:
        return max(prior, source - distance)
    if previous_source is not None and source < prior and previous_source < prior:
        return min(prior, source + distance)
    if source > prior:
        return source - distance
    return source + distance


def source_close(open_price: float, high: float, low: float, close: float, heikin_ashi: bool) -> float:
    """Return the selected close source without changing ATR inputs."""
    if heikin_ashi:
        return (open_price + high + low + close) / 4.0
    return close


def exit_limit_price(open_price: float, close: float) -> float:
    """Preserve the source limit formula, including its fixed factor of 65."""
    return close + abs(open_price - close) * TAKE_PROFIT_BODY_MULTIPLIER


@dataclass(frozen=True)
class TrailSignal:
    """Describe independent crossover results from both recursive trails."""

    buy: bool
    sell: bool
    trail_1: float | None
    trail_2: float | None

    @property
    def side(self) -> str | None:
        """Return the effective last source entry when both directions occur."""
        if self.sell:
            return "SELL"
        if self.buy:
            return "BUY"
        return None


class DualAtrSignalEngine:
    """Evaluate two independent Pine ATR trail crossover signals."""

    def __init__(
        self,
        atr_period_1: int,
        sensitivity_1: float,
        atr_period_2: int,
        sensitivity_2: float,
        use_heikin_ashi: bool,
    ) -> None:
        self.atr_1 = PineAtr(atr_period_1)
        self.atr_2 = PineAtr(atr_period_2)
        self.sensitivity_1 = sensitivity_1
        self.sensitivity_2 = sensitivity_2
        self.use_heikin_ashi = use_heikin_ashi
        self.previous_source: float | None = None
        self.trail_1: float | None = None
        self.trail_2: float | None = None

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> TrailSignal:
        """Consume one completed bar and return both source-direction flags."""
        atr_1 = self.atr_1.update(high, low, close)
        atr_2 = self.atr_2.update(high, low, close)
        source = source_close(open_price, high, low, close, self.use_heikin_ashi)
        previous_trail_1 = self.trail_1
        previous_trail_2 = self.trail_2

        if atr_1 is not None:
            self.trail_1 = update_trail(
                source,
                self.previous_source,
                atr_1,
                self.sensitivity_1,
                self.trail_1,
            )
        if atr_2 is not None:
            self.trail_2 = update_trail(
                source,
                self.previous_source,
                atr_2,
                self.sensitivity_2,
                self.trail_2,
            )

        buy = False
        sell = False
        for previous_trail, current_trail in (
            (previous_trail_1, self.trail_1),
            (previous_trail_2, self.trail_2),
        ):
            if self.previous_source is None or previous_trail is None or current_trail is None:
                continue
            buy = buy or (self.previous_source <= previous_trail and source > current_trail)
            sell = sell or (self.previous_source >= previous_trail and source < current_trail)

        self.previous_source = source
        return TrailSignal(buy, sell, self.trail_1, self.trail_2)


class DualAtrTrailingStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 445802."""

    instrument_id: InstrumentId
    bar_type: BarType
    sensitivity_1: PositiveFloat = 1.0
    atr_period_1: PositiveInt = 10
    sensitivity_2: PositiveFloat = 2.0
    atr_period_2: PositiveInt = 20
    use_heikin_ashi: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074


class DualAtrTrailingStop(Strategy):
    """Hourly long-short strategy using either ATR trail as an entry trigger.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed one-unit order maps to ``order_fraction``).
    An opposite signal cancels the source exit order, closes the position reduce-only and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders; the legacy two-unit netting reversal is gone. The added
    ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualAtrTrailingStopConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source hourly timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_engine(self) -> DualAtrSignalEngine:
        """Build fresh recursive state from the source parameters."""
        return DualAtrSignalEngine(
            atr_period_1=self.config.atr_period_1,
            sensitivity_1=self.config.sensitivity_1,
            atr_period_2=self.config.atr_period_2,
            sensitivity_2=self.config.sensitivity_2,
            use_heikin_ashi=self.config.use_heikin_ashi,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signal.side is not None:
            side = OrderSide.BUY if signal.side == "BUY" else OrderSide.SELL
            if not in_position:
                if not self._has_pending_orders():
                    self._enter(side, close)
                return
            if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
                # Close the opposite position first; open only once actually flat.
                self.cancel_all_orders(self.config.instrument_id)
                self._deferred_entry = (side, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if in_position:
            self._replace_source_exit(bar)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _update_signal(self, bar: Bar) -> TrailSignal:
        """Update indicators using completed source-bar values."""
        return self.signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, order_side: OrderSide, price: float) -> None:
        """Submit one managed opening order from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
                reduce_only=False,
            ),
        )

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

    def _replace_source_exit(self, bar: Bar) -> None:
        """Replace the source limit exit with the value calculated on this bar."""
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        self.cancel_all_orders(self.config.instrument_id)
        raw_price = exit_limit_price(bar.open.as_double(), bar.close.as_double())
        try:
            price = self.instrument.make_price(raw_price)
            quantity = self.instrument.make_qty(abs(position.quantity.as_double()))
        except ValueError:
            self.log.warning(f"Invalid source exit price or quantity: {raw_price}")
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if position.is_long else OrderSide.BUY,
            quantity=quantity,
            price=price,
            reduce_only=True,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry = None
