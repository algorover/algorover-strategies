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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "extreme-reversal-setup"


@dataclass(frozen=True)
class CandleValues:
    """Price values needed by the completed-bar signal calculation."""

    open: float
    high: float
    low: float
    close: float


class WilderRma:
    """Maintain Pine-compatible RMA values with an SMA seed."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        """Update the average and return None until the SMA seed is ready."""
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value

        self.value = (sample + (self.period - 1) * self.value) / self.period
        return self.value

    def reset(self) -> None:
        """Clear the seed and current value."""
        self._seed.clear()
        self.value = None


def reversal_signal(
    *,
    previous: CandleValues,
    current: CandleValues,
    average_body: float,
    average_range: float,
    body_ratio: float,
    range_multiplier: float,
) -> str | None:
    """Return the FMZ entry direction for two consecutive completed bars."""
    previous_range = abs(previous.high - previous.low)
    bearish_body = previous.open - previous.close
    bullish_body = previous.close - previous.open

    long_signal = (
        bearish_body >= body_ratio * previous_range
        and previous_range > average_range * range_multiplier
        and bearish_body > average_body
        and current.close > current.open
    )
    if long_signal:
        return "LONG"

    short_signal = (
        bullish_body >= body_ratio * previous_range
        and previous_range > average_range * range_multiplier
        and bullish_body > average_body
        and current.open > current.close
    )
    if short_signal:
        return "SHORT"
    return None


class ExtremeReversalSetupConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the extreme two-candle reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    body_ratio: float = 0.75
    lookback_period: int = 20
    range_multiplier: float = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: int = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class ExtremeReversalSetup(Strategy):
    """Reverse after an extreme candle and an opposite-colored candle.

    The prior candle supplies the extreme body and range. Pine RMA values are
    updated with the current candle before the prior candle is compared, which
    preserves the source series indexing and completed-bar semantics.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side only once the
    strategy is flat with no working orders. The added ``stop_loss_pct`` loss
    exit (not in the source) is measured from the actual average fill on
    completed bars; a hit cancels orders and latches reduce-only closes until
    actually flat.
    """

    def __init__(self, config: ExtremeReversalSetupConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._average_body = WilderRma(config.lookback_period)
        self._average_range = WilderRma(config.lookback_period)
        self._previous: CandleValues | None = None

    def _validate_config(self) -> None:
        if self.config.lookback_period <= 0:
            raise ValueError("lookback_period must be positive")
        if self.config.body_ratio < 0.0:
            raise ValueError("body_ratio must be non-negative")
        if self.config.range_multiplier < 0.0:
            raise ValueError("range_multiplier must be non-negative")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.order_fraction > 1.0 or self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if self.config.warmup_days <= 0:
            raise ValueError("warmup_days must be positive")
        required = self.config.bar_type.spec.timedelta * (self.config.lookback_period + 1)
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        signal = self._update_state(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(is_long, is_short)
            return
        if signal is None or self._has_pending_orders():
            return

        close = bar.close.as_double()
        if signal == "LONG" and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signal == "SHORT" and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _update_state(self, bar: Bar) -> str | None:
        current = CandleValues(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        average_body = self._average_body.update(abs(current.close - current.open))
        average_range = self._average_range.update(abs(current.high - current.low))
        previous = self._previous
        self._previous = current
        if previous is None or average_body is None or average_range is None:
            return None
        return reversal_signal(
            previous=previous,
            current=current,
            average_body=average_body,
            average_range=average_range,
            body_ratio=float(self.config.body_ratio),
            range_multiplier=float(self.config.range_multiplier),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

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
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending_orders():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float) -> Quantity | None:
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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._average_body.reset()
        self._average_range.reset()
        self._previous = None
        self._pending_reversal = None
        self._exit_pending = False
