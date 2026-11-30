from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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


STRATEGY_SLUG = "vwap-breakout-tracking"


class VwapBreakoutTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.75
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.91


class _SessionVwap:
    """Calculate close-price VWAP and reset it at each UTC trading day."""

    def __init__(self) -> None:
        self._session: str | None = None
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0

    @property
    def initialized(self) -> bool:
        return self._volume_sum > 0.0

    @property
    def value(self) -> float:
        if not self.initialized:
            raise RuntimeError("VWAP is not initialized")
        return self._price_volume_sum / self._volume_sum

    def update(self, session: str, close: float, volume: float) -> None:
        if session != self._session:
            self._session = session
            self._price_volume_sum = 0.0
            self._volume_sum = 0.0
        self._price_volume_sum += close * volume
        self._volume_sum += volume

    def reset(self) -> None:
        self._session = None
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0


@dataclass(frozen=True)
class _Signals:
    """Return structure for one completed bar's entry and exit decisions."""

    enter_long: bool
    enter_short: bool
    exit_long: bool
    exit_short: bool


class _SignalTracker:
    """Preserve Pine series assignment and crossover semantics bar by bar."""

    def __init__(self) -> None:
        self._closes: deque[float] = deque(maxlen=5)
        self._high_level: float | None = None
        self._low_level: float | None = None
        self._previous_close: float | None = None
        self._previous_vwap: float | None = None
        self._previous_high_level: float | None = None
        self._previous_low_level: float | None = None

    def update(self, *, high: float, low: float, close: float, vwap: float) -> _Signals:
        self._closes.append(close)
        if len(self._closes) == 5:
            close_4, close_3, close_2, close_1, close_0 = self._closes
            push_up = (
                close_0 > close_1 > close_2 > close_3
                and close_4 < vwap
                and close_3 > vwap
            )
            push_down = (
                close_0 < close_1 < close_2 < close_3
                and close_4 > vwap
                and close_3 < vwap
            )
            if push_up:
                self._high_level = high
            if push_down and close < vwap:
                self._low_level = low

        enter_long = (
            self._high_level is not None
            and self._previous_close is not None
            and self._previous_high_level is not None
            and close > self._high_level
            and self._previous_close <= self._previous_high_level
        )
        enter_short = (
            self._low_level is not None
            and self._previous_close is not None
            and self._previous_low_level is not None
            and close < self._low_level
            and self._previous_close >= self._previous_low_level
            and close < vwap
        )
        exit_long = (
            self._previous_close is not None
            and self._previous_vwap is not None
            and close < vwap
            and self._previous_close >= self._previous_vwap
        )
        exit_short = (
            self._previous_close is not None
            and self._previous_vwap is not None
            and close > vwap
            and self._previous_close <= self._previous_vwap
        )

        self._previous_close = close
        self._previous_vwap = vwap
        self._previous_high_level = self._high_level
        self._previous_low_level = self._low_level
        return _Signals(enter_long, enter_short, exit_long, exit_short)

    def reset(self) -> None:
        self._closes.clear()
        self._high_level = None
        self._low_level = None
        self._previous_close = None
        self._previous_vwap = None
        self._previous_high_level = None
        self._previous_low_level = None


class VwapBreakoutTracking(Strategy):
    """Trade persistent breakout levels after a four-close VWAP push.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``position_size_pct`` 75 maps to ``leverage x order_fraction`` = 0.75). A reversal closes
    reduce-only first and opens the new side in ``on_position_closed`` once the account is
    flat with nothing pending; a VWAP exit bar opens nothing, as in the source. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry, then latches until flat with
    nothing pending.
    """

    def __init__(self, config: VwapBreakoutTrackingConfig) -> None:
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
        self._vwap = _SessionVwap()
        self._tracker = _SignalTracker()
        self._last_close: float | None = None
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
            self._advance(data)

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
        signals = self._advance(bar)
        if signals is None:
            return None
        return {"long": signals.enter_long, "short": signals.enter_short,
                "exit_long": signals.exit_long, "exit_short": signals.exit_short,
                "exit_blocks_entry": True}

    def _advance(self, bar: Bar) -> _Signals | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        session = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            tz=timezone.utc,
        ).date().isoformat()
        self._vwap.update(session, close, volume)
        self._last_close = close
        if not self._vwap.initialized:
            return None
        return self._tracker.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            vwap=self._vwap.value,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._vwap.reset()
        self._tracker.reset()
        self._last_close = None
        self._exit_pending = False
        self._deferred_entry = None
