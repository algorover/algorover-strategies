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

STRATEGY_SLUG = "gandalf-median-long"


@dataclass(frozen=True)
class _BarPrices:
    body: float
    weighted: float
    median: float


class GandalfMedianLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    max_profit_closes: PositiveInt = 6
    max_bars: PositiveInt = 8
    use_alt_exit: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GandalfMedianLong(Strategy):
    """Gandalf median/weighted/body price comparison long-only system.

    FMZ index 2991 — Gandalf-Mean-Reversion-Quantitative-Trading-Strategy.md.
    Pine is long-only with limit entry at ``low + Enter_Gap``; this port uses
    a market order on the signal bar. ``AltExit=true`` makes reversal exits ignore
    the losing-trade gate in Pine.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The source
    exits only on bar count, profitable closes or reversal patterns, so a
    ``stop_loss_pct`` stop from the actual average fill is checked on completed
    bars; it cancels orders and latches reduce-only closes until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: GandalfMedianLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._history: deque[_BarPrices] = deque(maxlen=6)
        self._bars_since_entry = 0
        self._max_profit_count = 0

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
            self._append_prices(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._loss_stop_hit(bar.low.as_double())):
            self._run_exit_latch(is_long)
            self._append_prices(bar)
            return
        if self._has_pending():
            self._append_prices(bar)
            return

        current = self._prices(bar)
        flat = not is_long
        if flat:
            self._bars_since_entry = 0
            self._max_profit_count = 0
            if len(self._history) >= 4 and self._entry_signal(current):
                self._enter(bar.close.as_double())
        else:
            self._bars_since_entry += 1
            pos = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            avg_px = float(pos[0].avg_px_open) if pos else bar.close.as_double()
            if bar.close.as_double() > avg_px and self._bars_since_entry > 1:
                self._max_profit_count += 1
            if self._exit_signal(current, bar.close.as_double(), avg_px):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars_since_entry = 0
                self._max_profit_count = 0

        self._history.append(current)

    def _prices(self, bar: Bar) -> _BarPrices:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        return _BarPrices(
            body=(open_px + close) / 2.0,
            weighted=(high + low + close + close) / 4.0,
            median=(high + low) / 2.0,
        )

    def _append_prices(self, bar: Bar) -> None:
        self._history.append(self._prices(bar))

    def _at(self, offset: int) -> _BarPrices | None:
        if offset == 0:
            return None
        if len(self._history) < offset:
            return None
        return self._history[-offset]

    def _entry_signal(self, current: _BarPrices) -> bool:
        p1 = self._at(1)
        p2 = self._at(2)
        p3 = self._at(3)
        if p1 is None or p2 is None or p3 is None:
            return False
        branch_a = (
            p1.weighted < p1.median
            and p2.median <= p1.weighted
            and p2.body <= p3.weighted
        )
        branch_b = (
            p1.weighted < p3.median
            and current.body < p2.median
            and p1.body < p2.body
        )
        return branch_a or branch_b

    def _exit_signal(self, current: _BarPrices, close: float, avg_px: float) -> bool:
        if self._bars_since_entry - 1 >= int(self.config.max_bars):
            return True
        if self._max_profit_count >= int(self.config.max_profit_closes):
            return True
        p1 = self._at(1)
        p2 = self._at(2)
        p3 = self._at(3)
        p4 = self._at(4)
        if p1 is None or p2 is None or p3 is None or p4 is None:
            return False
        reversal = (
            (
                p1.weighted < p1.body
                and p2.median == p3.body
                and p1.body <= p4.body
            )
            or (
                p2.weighted < current.body
                and p4.median <= p3.weighted
                and p1.body <= p1.weighted
            )
        )
        if not reversal:
            return False
        if self.config.use_alt_exit:
            return True
        return close - avg_px < 0.0

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _loss_stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average fill; fails closed without a fill price."""
        average = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        if average <= 0.0:
            return True
        return low * 100.0 <= average * (100.0 - float(self.config.stop_loss_pct))

    def _run_exit_latch(self, is_long: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._bars_since_entry = 0
        self._max_profit_count = 0
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._history.clear()
        self._bars_since_entry = 0
        self._max_profit_count = 0
