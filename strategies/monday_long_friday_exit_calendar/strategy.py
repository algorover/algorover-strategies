from __future__ import annotations

from datetime import datetime, timedelta, timezone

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


def _pine_dayofweek(dt: datetime) -> int:
    """Pine ``dayofweek``: Sunday=1 … Saturday=7."""
    return (dt.weekday() + 1) % 7 + 1


STRATEGY_SLUG = "monday-long-friday-exit-calendar"


class MondayLongFridayExitCalendarConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    from_year: PositiveInt = 2020
    from_month: PositiveInt = 1
    long_only: bool = True
    use_stop_loss: bool = False
    stop_loss_pct: PositiveFloat = 0.0015
    protective_stop_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class MondayLongFridayExitCalendar(Strategy):
    """Monday long and Friday exit calendar swing.

    FMZ index 4746 (Monthly-Opening-Long-and-Month-end-Closing-Strategy.md).
    Executable Pine opens long on Monday and closes or shorts on Friday after the
    configured start timestamp; title mentions month boundaries but code uses
    weekday calendar only. Optional percent stop replaces Pine ``$150`` literal.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: initial port; ``long_only`` default true per Pine.
    Changelog 2026-08-20: review — Monday flip from Friday short; Friday short
    closes long first when ``long_only`` is false.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A reversal
    (``long_only`` false) closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. The optional source stop
    (``use_stop_loss``, fraction ``stop_loss_pct``) is measured from the actual
    average entry price. V3 adds an always-on ``protective_stop_pct`` loss exit from
    ``avg_px_open`` (so it survives a restart), checked on completed bars; it, and a
    net position without a strategy position record, close through a persistent
    exit latch (cancel orders, keep closing reduce-only until flat; no entry
    meanwhile).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, added protective stop and exit latch.
    """

    def __init__(self, config: MondayLongFridayExitCalendarConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.protective_stop_pct < 100:
            raise ValueError("protective_stop_pct must be at least 0.1 and below 100")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct is a fraction: at least 0.0001 and below 1")
        if not 1 <= config.from_month <= 12:
            raise ValueError("from_month must be 1-12")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._start_ns = int(
            datetime(config.from_year, config.from_month, 1, tzinfo=timezone.utc).timestamp()
            * 1_000_000_000
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if self._has_pending():
            return
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None:
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return
            if self._stop_hit(bar.high.as_double(), bar.low.as_double(), entry, is_long=is_long):
                self._latch_exit(True)
                return
            if self.config.use_stop_loss:
                pct = float(self.config.stop_loss_pct)
                if is_long and bar.low.as_double() < entry * (1.0 - pct):
                    self.close_all_positions(trade_id, reduce_only=True)
                    return
                if is_short and bar.high.as_double() > entry * (1.0 + pct):
                    self.close_all_positions(trade_id, reduce_only=True)
                    return
        if signals is None:
            return
        long_entry, friday_sig = signals
        close = bar.close.as_double()

        if friday_sig:
            if self.config.long_only and is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                return
            if not self.config.long_only and not is_short:
                self._open(OrderSide.SELL, close, close_first=is_long, closing=False)
                return
            return

        if long_entry and not is_long:
            self._open(OrderSide.BUY, close, close_first=is_short, closing=False)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if bar.ts_event < self._start_ns:
            return None
        dow = _pine_dayofweek(ts)
        long_entry = dow == 2
        friday_sig = dow == 6
        if not trade:
            return None
        return long_entry, friday_sig

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, entry: float, *, is_long: bool) -> bool:
        """Protective stop from the actual average entry, scaled by 100 to avoid float misses."""
        pct = float(self.config.protective_stop_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _open(self, side: OrderSide, price: float, *, close_first: bool, closing: bool) -> None:
        if close_first or closing:
            # Close the old side first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            if close_first:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
