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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma-crossover-bull-market-support-band"


class SourceSma:
    """Calculate the source SMA over a fixed rolling window."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self.previous: float | None = None
        self._values: deque[float] = deque()
        self._total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    def update(self, value: float) -> None:
        self.previous = self.value
        self._values.append(value)
        self._total += value
        if len(self._values) > self.period:
            self._total -= self._values.popleft()
        self.value = self._total / self.period if self.initialized else None

    def reset(self) -> None:
        self.value = None
        self.previous = None
        self._values.clear()
        self._total = 0.0


class SourceEma:
    """Calculate the source EMA and delay readiness for a full period."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None
        self.previous: float | None = None
        self._count = 0

    @property
    def initialized(self) -> bool:
        return self._count >= self.period

    def update(self, value: float) -> None:
        self.previous = self.value
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        self._count += 1

    def reset(self) -> None:
        self.value = None
        self.previous = None
        self._count = 0


def crossover_direction(
    *,
    previous_sma: float,
    previous_ema: float,
    current_sma: float,
    current_ema: float,
) -> int:
    """Return 1 when EMA crosses above SMA, -1 below, or 0."""
    if current_ema > current_sma and previous_ema <= previous_sma:
        return 1
    if current_ema < current_sma and previous_ema >= previous_sma:
        return -1
    return 0


def confirmed_direction(
    *,
    cross_direction: int,
    previous_close: float,
    current_close: float,
) -> int:
    """Apply the source close-to-close confirmation to a raw cross."""
    if cross_direction > 0 and current_close > previous_close:
        return 1
    if cross_direction < 0 and current_close < previous_close:
        return -1
    return 0


class EmaSmaCrossoverBullMarketSupportBandConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 452280."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 20
    ema_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 22
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.06113
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0734


class EmaSmaCrossoverBullMarketSupportBandStrategy(Strategy):
    """Daily bidirectional EMA-SMA crossover with price confirmation.

    Managed runtime contract: every entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1.0 HYPE maps to ``order_fraction``). A confirmed opposite cross
    closes reduce-only first and opens only once flat with no working orders
    (the legacy single double-size reversal order is removed). Added risk exit:
    ``stop_loss_pct`` from the actual average fill on completed bars; a hit, or
    a position without a strategy position record (e.g. after a restart),
    cancels orders and latches reduce-only closes until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, fill-based percent stop and exit latch.
    """

    def __init__(self, config: EmaSmaCrossoverBullMarketSupportBandConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[int, float] | None = None
        self.instrument: Instrument | None = None
        self.sma = SourceSma(config.sma_period)
        self.ema = SourceEma(config.ema_period)
        self._previous_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A reversal that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        exiting = self._risk_exit_active(bar)
        self._process_bar(
            bar,
            allow_orders=not exiting and bar.ts_event >= self.config.trade_start_ns,
        )
        if exiting:
            self._run_exit_latch()

    def _risk_exit_active(self, bar: Bar) -> bool:
        """Latch the exit on a fill-based stop hit; stays set until flat with no orders."""
        if self._exit_pending:
            return True
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if is_long or self.portfolio.is_net_short(instrument_id):
            if self._stop_hit(long=is_long, high=bar.high.as_double(), low=bar.low.as_double()):
                self._exit_pending = True
        return self._exit_pending

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        previous_close = self._previous_close
        self.sma.update(close)
        self.ema.update(close)
        self._previous_close = close

        if not self._indicators_ready() or previous_close is None or not allow_orders:
            return

        assert self.sma.previous is not None
        assert self.sma.value is not None
        assert self.ema.previous is not None
        assert self.ema.value is not None
        cross = crossover_direction(
            previous_sma=self.sma.previous,
            previous_ema=self.ema.previous,
            current_sma=self.sma.value,
            current_ema=self.ema.value,
        )
        if cross == 0:
            return

        confirmed = confirmed_direction(
            cross_direction=cross,
            previous_close=previous_close,
            current_close=close,
        )
        self._apply_cross(cross_direction=cross, confirmed=confirmed != 0, close=close)

    def _indicators_ready(self) -> bool:
        """Require current and prior values for both moving averages."""
        return (
            self.sma.initialized
            and self.ema.initialized
            and self.sma.previous is not None
            and self.ema.previous is not None
        )

    def _apply_cross(self, *, cross_direction: int, confirmed: bool, close: float) -> None:
        """Enter on confirmation and always close the opposite source entry."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        has_opposite = is_short if cross_direction > 0 else is_long

        if confirmed:
            if (cross_direction > 0 and is_long) or (cross_direction < 0 and is_short):
                return
            if self._open_orders():
                return
            if has_opposite:
                # Close reduce-only first; the new side opens only once actually flat.
                self._pending_entry = (cross_direction, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._submit_entry(cross_direction, close)
        elif has_opposite:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _submit_entry(self, direction: int, price: float) -> None:
        """Submit one managed-size entry while flat."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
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

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        direction, price = pending
        self._submit_entry(direction, price)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.sma.reset()
        self.ema.reset()
        self._previous_close = None
        self._exit_pending = False
        self._pending_entry = None
