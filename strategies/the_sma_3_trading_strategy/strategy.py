from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "the-sma-3-trading-strategy"


def stop_loss_hit(side: int, high: float, low: float, average: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar reached the percent stop from the average fill.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if side == 0 or average <= 0.0:
        return False
    if side > 0:
        return low * 100.0 <= average * (100.0 - stop_loss_pct)
    return high * 100.0 >= average * (100.0 + stop_loss_pct)


@dataclass(frozen=True)
class SMA3Levels:
    """Return the current SMA bands and whether the bar crossed the SMA."""

    middle: float | None
    upper: float | None
    lower: float | None
    exit_position: bool


class SMA3Signal:
    """Calculate the three source lines from completed daily bars."""

    def __init__(self, period: int, offset_percent: float) -> None:
        if period < 1:
            raise ValueError("period must be positive")
        if offset_percent <= 0.0:
            raise ValueError("offset_percent must be positive")
        self.period = period
        self.offset_percent = offset_percent
        self.closes: deque[float] = deque(maxlen=period)

    def update(self, *, high: float, low: float, close: float) -> SMA3Levels:
        """Return source-equivalent levels after adding one completed bar."""
        self.closes.append(close)
        if len(self.closes) < self.period:
            return SMA3Levels(None, None, None, False)

        middle = sum(self.closes) / self.period
        offset_ratio = self.offset_percent / 100.0
        return SMA3Levels(
            middle=middle,
            upper=middle * (1.0 + offset_ratio),
            lower=middle * (1.0 - offset_ratio),
            exit_position=high > middle and low < middle,
        )


class TheSMA3TradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 426320 execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = False
    sma_period: PositiveInt = 20
    offset_percent: PositiveFloat = 15.0
    max_entries: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 5.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class TheSMA3TradingStrategy(Strategy):
    """Place SMA-band limit entries and exit when a daily bar spans the SMA.

    Changelog 2026-09-26: Strategy Refactor V3. Every resting limit entry (at most
    ``max_entries`` filled entries per direction, as in the source) is sized by the
    shared managed capital-fraction decision with the Runtime exposure snapshot,
    which counts the open position and reserved opening orders; a second entry
    submitted on the same bar excludes the first from the snapshot and adds its
    notional back explicitly. ``order_fraction`` 0.2 at leverage 5 replaces the
    source ``equity_percent`` 100 of the account balance per entry. The source has
    no loss exit, so ``stop_loss_pct`` from the actual average fill is checked on
    completed bars; it cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: TheSMA3TradingStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        sides = max(1, int(config.allow_long) + int(config.allow_short))
        if config.order_fraction * config.max_entries * sides > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries x sides exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        expected = BarType.from_str(f"{config.instrument_id}-1-DAY-LAST-EXTERNAL")
        if config.bar_type.spec.timedelta != expected.spec.timedelta:
            raise ValueError("input bar interval must be one day")
        self.instrument: Instrument | None = None
        self.signal = SMA3Signal(config.sma_period, config.offset_percent)
        self.received_live_bar = False
        self.entry_counts = {"LONG": 0, "SHORT": 0}
        self.entry_order_ids: dict[str, object] = {}
        self._exit_pending = False
        self._bar_legs: list[tuple[str, float]] = []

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
        if not self.received_live_bar:
            self.received_live_bar = True
        self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        levels = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders:
            return
        instrument_id = self.config.instrument_id
        side = (
            1 if self.portfolio.is_net_long(instrument_id)
            else -1 if self.portfolio.is_net_short(instrument_id)
            else 0
        )
        stop_now = stop_loss_hit(
            side,
            bar.high.as_double(),
            bar.low.as_double(),
            self._average_entry(),
            float(self.config.stop_loss_pct),
        )
        if stop_now or self._exit_pending:
            if self._latch_exit(side != 0) or stop_now:
                return
        if levels.middle is None:
            return
        if levels.exit_position:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.entry_counts = {"LONG": 0, "SHORT": 0}
            self.entry_order_ids.clear()
            return

        assert levels.lower is not None
        assert levels.upper is not None
        self._bar_legs = []
        if self.config.allow_long:
            self._refresh_entry("LONG", levels.lower, bar.close.as_double())
        if self.config.allow_short:
            self._refresh_entry("SHORT", levels.upper, bar.close.as_double())

    def _refresh_entry(self, side: str, limit_price: float, close: float) -> None:
        """Create or reprice the one working source entry for a direction."""
        if self.entry_counts[side] >= self.config.max_entries:
            return
        existing_id = self.entry_order_ids.get(side)
        if existing_id is not None:
            existing = self.cache.order(existing_id)
            if existing is not None and existing.is_open:
                assert self.instrument is not None
                self.modify_order(existing, price=self.instrument.make_price(limit_price))
                return
            self.entry_order_ids.pop(side, None)

        order = self._build_entry_order(side, limit_price, close)
        if order is None:
            return
        self.entry_order_ids[side] = order.client_order_id
        self.submit_order(order)
        assert self.instrument is not None
        self._bar_legs.append(
            (str(order.client_order_id), float(order.quantity) * close * float(self.instrument.multiplier)),
        )

    def _build_entry_order(self, side: str, limit_price: float, close: float):
        """Build a managed-size limit order, or return None when sizing rejects it."""
        assert self.instrument is not None
        quantity = self._qty(close, tuple(self._bar_legs))
        if quantity is None:
            return None
        return self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
            price=self.instrument.make_price(limit_price),
        )

    def _qty(self, price: float, prior_legs: tuple[tuple[str, float], ...] = ()):
        """Size one entry from the Runtime snapshot plus this bar's earlier entries.

        Earlier entries are excluded from the snapshot and added back explicitly at their
        submitted notional so an entry is counted exactly once whether or not the Runtime
        has already reserved it.
        """
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.entry_counts = {"LONG": 0, "SHORT": 0}
        self.entry_order_ids.clear()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else 0.0

    def on_order_filled(self, event) -> None:
        """Count filled source entries so the five-entry pyramid is bounded."""
        for side, client_order_id in tuple(self.entry_order_ids.items()):
            if event.client_order_id == client_order_id:
                self.entry_counts[side] += 1
                self.entry_order_ids.pop(side, None)
                break

    def on_order_canceled(self, event) -> None:
        self._forget_entry_order(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        self._forget_entry_order(event.client_order_id)

    def on_order_expired(self, event) -> None:
        self._forget_entry_order(event.client_order_id)

    def _forget_entry_order(self, client_order_id) -> None:
        """Forget a terminal entry order without changing the fill count."""
        for side, tracked_id in tuple(self.entry_order_ids.items()):
            if tracked_id == client_order_id:
                self.entry_order_ids.pop(side, None)
                break

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal = SMA3Signal(self.config.sma_period, self.config.offset_percent)
        self.received_live_bar = False
        self.entry_counts = {"LONG": 0, "SHORT": 0}
        self.entry_order_ids.clear()
        self._exit_pending = False
        self._bar_legs = []
