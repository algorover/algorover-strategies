from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def woodie_pivot(*, high: float, low: float, close: float) -> float:
    return (high + low + (close * 2.0)) / 4.0


STRATEGY_SLUG = "woodie-pivot-stance"


class WoodiePivotStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39
    warmup_days: PositiveInt = 10


class WoodiePivotStance(Strategy):
    """Woodie daily pivot sticky stance with optional reverse.

    FMZ index 2949 (Woodie-Pivot-Points-Backtest-Strategy.md). Prior-day HLC
    via daily bars feeds ``xPP = (H + L + 2*C) / 4``. Sticky ``pos``: long on
    pivot crossover up (``close[1] < xPP[1] and close > xPP``), short when
    ``close < xPP``, else hold. ``xPP[1]`` is the prior *signal-bar* pivot
    (constant within a day once the daily pivot is fixed). ``request.security``
    daily feed is approximated with subscribed daily bars.
    ``notional_fraction`` replaces Pine fixed sizing; plot colors omitted.

    Changelog:
    - 2026-08-12: Compare crossover against prior signal-bar pivot (xPP[1]),
      not the prior calendar-day pivot kept for the whole session.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A reversal closes
    reduce-only first and opens the new side in ``on_position_closed`` once the account is
    flat with nothing pending. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual average
    entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: WoodiePivotStanceConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_daily_bar_type()
        self._pivot = 0.0
        self._signal_prev_pivot: float | None = None
        self._prev_close: float | None = None
        self._pos = 0
        self._pending_daily_hlc: tuple[float, float, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _resolve_daily_bar_type(self) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{self.config.daily_bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None
        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated: list[BarType] = []

        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

        if self.daily_composite_bar_type is None:
            self.request_bars(self.daily_bar_type, start=start)
            self.subscribe_bars(self.daily_bar_type)
        else:
            aggregated.append(self.daily_composite_bar_type)
            self.subscribe_bars(self.daily_composite_bar_type)
            self.request_aggregated_bars(aggregated, start=start)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_daily_bar(data):
            self._on_daily_bar(data)
        elif data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if self._is_daily_bar(bar):
            self._on_daily_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        signals = self._signals(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        closing = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if not (closing and signals.get("exit_blocks_entry", False)):
            holds_long = is_long and not closing
            holds_short = is_short and not closing
            if signals["long"] and not holds_long:
                side = OrderSide.BUY
            elif signals["short"] and not holds_short:
                side = OrderSide.SELL
        if in_position and (closing or side is not None):
            # Close reduce-only first; a new position opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        possig = self._on_signal_bar(bar, trade=True)
        if possig is None:
            return None
        return {"long": possig == 1, "short": possig == -1, "exit_long": False, "exit_short": False}

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite_bar_type is not None and bar.bar_type == self.daily_composite_bar_type

    def _on_daily_bar(self, bar: Bar) -> None:
        if self._pending_daily_hlc is not None:
            high, low, close = self._pending_daily_hlc
            self._pivot = woodie_pivot(high=high, low=low, close=close)
        self._pending_daily_hlc = (
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> int | None:
        if self._pivot <= 0.0:
            self._prev_close = bar.close.as_double()
            return None

        close = bar.close.as_double()
        prev_close = self._prev_close
        # Pine xPP[1]: pivot value on the previous chart/signal bar
        prev_pivot = self._signal_prev_pivot if self._signal_prev_pivot is not None else self._pivot

        pos = self._pos
        if prev_close is not None and prev_close < prev_pivot and close > self._pivot:
            pos = 1
        elif close < self._pivot:
            pos = -1

        possig = pos
        if self.config.trade_reverse:
            if possig == 1:
                possig = -1
            elif possig == -1:
                possig = 1

        self._pos = pos
        self._prev_close = close
        self._signal_prev_pivot = self._pivot

        if not trade or possig == 0:
            return None
        return possig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        if self.daily_composite_bar_type is not None:
            self.unsubscribe_bars(self.daily_composite_bar_type)
        elif self.daily_bar_type != self.signal_bar_type:
            self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._pivot = 0.0
        self._signal_prev_pivot = None
        self._prev_close = None
        self._pos = 0
        self._pending_daily_hlc = None
        self._exit_pending = False
        self._deferred_entry = None
