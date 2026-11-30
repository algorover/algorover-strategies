from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "vwap-stdev-lower-cross-long"


def _bar_utc_date(bar: Bar) -> date:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


class VwapStdevLowerCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stdev_above: PositiveFloat = 1.28
    stdev_below: PositiveFloat = 1.28
    take_profit_pct: PositiveFloat = 0.002
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapStdevLowerCrossLong(Strategy):
    """Session VWAP stdev-band lower cross long with percent take-profit.

    FMZ index 3675 (Statistical-Dual-Standard-Deviation-VWAP-Breakout-Trading-Strategy.md).
    Pine ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Long when close crosses below the lower
    ``myvwap - devDn1 * dev`` band; exit when unrealized gain reaches ``take_profit_pct``
    (Pine ``profitTarget`` dollars converted to entry-percent for crypto perps). Session
    VWAP resets daily on hl2*volume. Pine ``gapMinutes`` is intraday-only and omitted on
    daily bars. V3: ``order_fraction`` of initial capital x leverage under the Runtime
    exposure cap replaces percent-of-equity sizing; an entry on a take-profit bar opens
    once flat; an added ``stop_loss_pct`` from the actual average fill latches
    reduce-only closes.
    """

    def __init__(self, config: VwapStdevLowerCrossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100.0)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._vwapsum = 0.0
        self._volumesum = 0.0
        self._v2sum = 0.0
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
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
        state = self._advance(bar, trade=True)
        if self._guard(bar) or state is None or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        closed = False
        if is_long:
            # Source anchor is the entry signal close; after a restart use the actual fill.
            entry = self._entry_price if self._entry_price > 0.0 else self._avg_entry()
            if entry is not None:
                gain_pct = (close - entry) / entry * 100.0
                if gain_pct >= float(self.config.take_profit_pct):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._entry_price = 0.0
                    is_long = False
                    closed = True
        if state["long_signal"] and not is_long:
            if closed:
                # Take-profit close submitted above: open once the position is closed.
                self._deferred_entry = (OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)

    def _guard(self, bar: Bar) -> bool:
        """V3 exit latch and loss exit; True means the bar is consumed by the exit path."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return True
        if (is_long or is_short) and self._stop_hit(bar, is_long=is_long):
            self._latch_exit(True)
            return True
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            self._session_date = bar_date
            self._vwapsum = 0.0
            self._volumesum = 0.0
            self._v2sum = 0.0

        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        volume = bar.volume.as_double()
        self._vwapsum += hl2 * volume
        self._volumesum += volume
        self._v2sum += volume * hl2 * hl2
        if self._volumesum <= 0.0:
            self._stash_bar(bar, None)
            return None

        myvwap = self._vwapsum / self._volumesum
        variance = max(self._v2sum / self._volumesum - myvwap * myvwap, 0.0)
        dev = variance**0.5
        lower = myvwap - float(self.config.stdev_below) * dev

        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        long_signal = False
        if prev_close is not None and prev_lower is not None:
            long_signal = close < lower and prev_close >= prev_lower

        self._stash_bar(bar, lower)
        if not trade:
            return None
        return {"long_signal": long_signal}

    def _stash_bar(self, bar: Bar, lower: float | None) -> None:
        self._prev_close = bar.close.as_double()
        self._prev_lower = lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self._entry_price = price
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
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _on_flat(self) -> None:
        self._entry_price = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (None without a record)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state).

        A net position without a strategy position record exits rather than stay unprotected.
        """
        entry = self._avg_entry()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._session_date = None
        self._vwapsum = self._volumesum = self._v2sum = 0.0
        self._prev_close = self._prev_lower = None
        self._entry_price = 0.0
