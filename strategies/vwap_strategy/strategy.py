from __future__ import annotations

from datetime import timedelta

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


STRATEGY_SLUG = "vwap-strategy"


class VwapStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 14
    take_profit_pct: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapStrategy(Strategy):
    """Trade close-price crosses of a cumulative typical-price VWAP.

    This is a bar-faithful port of FMZ strategy 437032. The source declares a
    period input but does not use it in the VWAP calculation, so ``period`` is
    retained as configuration metadata while the accumulator remains unbounded.
    Profit and loss exits use bar closes, matching the source conditions.

    V3: ``order_fraction`` of initial capital x leverage under the Runtime exposure
    cap; reversals close reduce-only first and open once flat; the close-based stop
    from the actual average fill is checked first and latches reduce-only closes.
    """

    def __init__(self, config: VwapStrategyConfig) -> None:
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
        self._typical_price_volume = 0.0
        self._volume = 0.0
        self._previous_close: float | None = None
        self._previous_vwap: float | None = None
        self._submitted_entry_price = 0.0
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
        close = bar.close.as_double()
        long_signal, short_signal = self._advance(bar)
        if self._guard(bar):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._has_pending():
            return
        if long_signal:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._open(OrderSide.BUY, close)
            return
        if short_signal:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._open(OrderSide.SELL, close)
            return
        entry_price = self._position_entry_price()
        if entry_price <= 0.0:
            return
        if self.exit_triggered(
            close=close,
            entry_price=entry_price,
            is_long=is_long,
            take_profit_pct=float(self.config.take_profit_pct),
            stop_loss_pct=float(self.config.stop_loss_pct),
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submitted_entry_price = 0.0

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

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source close-based stop from the actual average fill (restart-safe).

        A net position without a strategy position record exits rather than stay unprotected.
        """
        entry = self._avg_entry()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        close = bar.close.as_double()
        if is_long:
            return close * 100.0 <= entry * (100.0 - pct)
        return close * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        typical_price = (high + low + close) / 3.0
        self._typical_price_volume += typical_price * volume
        self._volume += volume
        vwap = self._typical_price_volume / self._volume if self._volume > 0.0 else None

        long_signal, short_signal = self.cross_signals(
            previous_close=self._previous_close,
            previous_vwap=self._previous_vwap,
            close=close,
            vwap=vwap,
        )
        self._previous_close = close
        self._previous_vwap = vwap
        return long_signal, short_signal

    @staticmethod
    def cross_signals(
        *,
        previous_close: float | None,
        previous_vwap: float | None,
        close: float,
        vwap: float | None,
    ) -> tuple[bool, bool]:
        """Return long and short crossover flags in that order."""
        if previous_close is None or previous_vwap is None or vwap is None:
            return False, False
        long_signal = previous_close <= previous_vwap and close > vwap
        short_signal = previous_close >= previous_vwap and close < vwap
        return long_signal, short_signal

    @staticmethod
    def exit_triggered(
        *,
        close: float,
        entry_price: float,
        is_long: bool,
        take_profit_pct: float,
        stop_loss_pct: float,
    ) -> bool:
        """Evaluate the source close-based take-profit and stop-loss rules."""
        if entry_price <= 0.0:
            return False
        ratio = close / entry_price
        if is_long:
            return ratio >= 1.0 + take_profit_pct / 100.0 or ratio <= 1.0 - stop_loss_pct / 100.0
        return ratio <= 1.0 - take_profit_pct / 100.0 or ratio >= 1.0 + stop_loss_pct / 100.0

    def _position_entry_price(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            return float(positions[0].avg_px_open)
        return self._submitted_entry_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self._submitted_entry_price = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only first; open the new side once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _quantity(self, price: float):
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
        self._submitted_entry_price = 0.0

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._typical_price_volume = 0.0
        self._volume = 0.0
        self._previous_close = None
        self._previous_vwap = None
        self._submitted_entry_price = 0.0
