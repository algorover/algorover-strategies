from __future__ import annotations

from datetime import datetime, timedelta, timezone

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


def _week_key(ts_event_ns: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(ts_event_ns / 1_000_000_000, tz=timezone.utc)
    iso = dt.isocalendar()
    return iso[0], iso[1]


STRATEGY_SLUG = "vwap-fibo-deviation"


class VwapFiboDeviationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fib1: PositiveFloat = 1.618
    fib2: PositiveFloat = 2.618
    dev_min: PositiveFloat = 150.0
    warmup_days: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapFiboDeviation(Strategy):
    """Weekly VWAP with Fibonacci deviation-band entries and VWAP/band exits.

    FMZ index 3008 (基于价格偏离的趋势追踪策略Deviation-Based-Trend-Tracking-Strategy.md).
    Executable Pine: long on bull band touch/reclaim; short on bear; closes on VWAP cross
    or outer-band breach.     Weekly session VWAP on signal bars approximates Pine ``reso=W``.
    Source ``period: 1m`` → used TF ``1-MINUTE-LAST-EXTERNAL`` (pulled 120d).
    ``dev_min`` is Pine ``dev`` input.
    Review 2026-08-13: store prior-bar Fib bands from completed levels (not
    ``prev_vwap`` with current ``sd``) so ``Fibm*[1]`` / ``Fibp*[1]`` match Pine.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A reversal, or a
    re-entry on the bar of a VWAP/band exit, closes reduce-only first and opens in
    ``on_position_closed`` once the account is flat with nothing pending. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry, then latches until flat with
    nothing pending.
    """

    def __init__(self, config: VwapFiboDeviationConfig) -> None:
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
        self._week: tuple[int, int] | None = None
        self._add_source = 0.0
        self._add_vol = 0.0
        self._sn = 0.0
        self._prev_vwap: float | None = None
        self._vwap: float | None = None
        self._sd: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev2_low: float | None = None
        self._prev2_high: float | None = None
        self._fibm1: float | None = None
        self._fibm2: float | None = None
        self._fibp1: float | None = None
        self._fibp2: float | None = None
        self._prev_fibm1: float | None = None
        self._prev_fibm2: float | None = None
        self._prev2_fibm1: float | None = None
        self._prev_fibp1: float | None = None
        self._prev_fibp2: float | None = None
        self._prev2_fibp1: float | None = None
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
            self._update_levels(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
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
        """Advance the weekly levels and return the source entry/exit conditions."""
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev2_low = self._prev2_low
        prev2_high = self._prev2_high
        prev_fibm1 = self._prev_fibm1
        prev_fibm2 = self._prev_fibm2
        prev2_fibm1 = self._prev2_fibm1
        prev_fibp1 = self._prev_fibp1
        prev_fibp2 = self._prev_fibp2
        prev2_fibp1 = self._prev2_fibp1
        prev_vwap = self._prev_vwap

        self._update_levels(bar)
        if self._vwap is None or self._sd is None or self._sd <= float(self.config.dev_min):
            self._stash_bar(bar)
            return None

        low = bar.low.as_double()
        high = bar.high.as_double()
        fib1 = float(self.config.fib1)
        fib2 = float(self.config.fib2)
        vwap = self._vwap
        sd = self._sd
        fibp1 = self._fibp1 if self._fibp1 is not None else vwap + fib1 * sd
        fibp2 = self._fibp2 if self._fibp2 is not None else vwap + fib2 * sd
        fibm1 = self._fibm1 if self._fibm1 is not None else vwap - fib1 * sd
        fibm2 = self._fibm2 if self._fibm2 is not None else vwap - fib2 * sd

        bull = (
            prev_low is not None
            and prev_fibm1 is not None
            and prev2_low is not None
            and prev2_fibm1 is not None
            and prev_fibm2 is not None
            and prev_low < prev_fibm1
            and prev2_low >= prev2_fibm1
            and prev_low >= prev_fibm2
            and low > fibm2
            and low < fibm1
        )
        bear = (
            prev_high is not None
            and prev_fibp1 is not None
            and prev2_high is not None
            and prev2_fibp1 is not None
            and prev_fibp2 is not None
            and prev_high > prev_fibp1
            and prev2_high <= prev2_fibp1
            and prev_high <= prev_fibp2
            and high < fibp2
            and high > fibp1
        )

        close_long = bool(
            prev_high is not None
            and prev_vwap is not None
            and (
                high > vwap and prev_high <= prev_vwap
                or low < fibm2 and prev_low is not None and prev_low >= self._prev_fibm2
            )
        )
        close_short = bool(
            prev_low is not None
            and prev_vwap is not None
            and (
                low < vwap and prev_low >= prev_vwap
                or high > fibp2 and prev_high is not None and prev_high <= self._prev_fibp2
            )
        )
        self._stash_bar(bar)
        return {"long": bool(bull), "short": bool(bear),
                "exit_long": close_long, "exit_short": close_short}

    def _update_levels(self, bar: Bar) -> None:
        week = _week_key(bar.ts_event)
        debut = self._week is None or week != self._week
        if debut:
            self._week = week
            self._sn = 0.0

        hlc3 = (
            bar.high.as_double() + bar.low.as_double() + bar.close.as_double()
        ) / 3.0
        vol = bar.volume.as_double()
        bar_source = hlc3 * vol
        bar_vol = vol

        if debut:
            self._add_source = bar_source
            self._add_vol = bar_vol
        else:
            self._add_source += bar_source
            self._add_vol += bar_vol

        if self._add_vol <= 0.0:
            return

        prev_vwap = self._vwap
        vwap = self._add_source / self._add_vol
        if not debut and prev_vwap is not None:
            self._sn += vol * (hlc3 - prev_vwap) * (hlc3 - vwap)
        sd = (self._sn / self._add_vol) ** 0.5 if self._add_vol > 0.0 else 0.0

        self._prev_vwap = prev_vwap
        self._vwap = vwap
        self._sd = sd

        if sd > 0.0:
            fib1 = float(self.config.fib1)
            fib2 = float(self.config.fib2)
            if self._fibm1 is not None:
                self._prev_fibm1 = self._fibm1
                self._prev_fibm2 = self._fibm2
                self._prev_fibp1 = self._fibp1
                self._prev_fibp2 = self._fibp2
            self._fibm1 = vwap - fib1 * sd
            self._fibm2 = vwap - fib2 * sd
            self._fibp1 = vwap + fib1 * sd
            self._fibp2 = vwap + fib2 * sd

    def _stash_bar(self, bar: Bar) -> None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._prev2_low = self._prev_low
        self._prev2_high = self._prev_high
        self._prev2_fibm1 = self._prev_fibm1
        self._prev2_fibp1 = self._prev_fibp1
        self._prev_low = low
        self._prev_high = high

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

    def on_reset(self) -> None:
        self._week = None
        self._add_source = 0.0
        self._add_vol = 0.0
        self._sn = 0.0
        self._prev_vwap = None
        self._vwap = None
        self._sd = None
        self._prev_low = None
        self._prev_high = None
        self._prev2_low = None
        self._prev2_high = None
        self._fibm1 = None
        self._fibm2 = None
        self._fibp1 = None
        self._fibp2 = None
        self._prev_fibm1 = None
        self._prev_fibm2 = None
        self._prev2_fibm1 = None
        self._prev_fibp1 = None
        self._prev_fibp2 = None
        self._prev2_fibp1 = None
        self._exit_pending = False
        self._deferred_entry = None
