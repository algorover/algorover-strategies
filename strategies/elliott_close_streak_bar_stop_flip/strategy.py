from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "elliott-close-streak-bar-stop-flip"


class ElliottCloseStreakBarStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    consecutive_closes: PositiveInt = 3
    days_ago: PositiveInt = 9
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ElliottCloseStreakBarStopFlip(Strategy):
    """Consecutive close streak plus N-bar momentum with signal-bar stop flip.

    FMZ index 5277 (Elliott-Wave-Theory-4-9-Impulse-Wave-Automatic-Detection-Trading-Strategy.md).
    Executable Pine: ``consclos`` rising/falling close chain AND ``close > close[daysago]``
    (or inverse for short); ``strategy.entry`` when flat or opposite side; ``strategy.exit``
    stop at signal bar low/high. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. An opposite signal closes reduce-only first
    and opens in ``on_position_closed`` only when flat with no pending orders. A
    signal-bar stop hit cancels open orders and closes reduce-only through a
    persistent latch until flat with nothing pending; no entry on that bar. After a
    restart a position without its signal-bar stop (or without a strategy position
    record) is latch-closed the same way, since no preset stop distance exists.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    flip and exit latch.
    """

    def __init__(self, config: ElliottCloseStreakBarStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        need = int(config.days_ago) + int(config.consecutive_closes) + 2
        self._closes: deque[float] = deque(maxlen=need)
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
            self._advance(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_price > 0.0 and (
            (is_long and low <= self._stop_price) or (is_short and high >= self._stop_price)
        )
        # Restart lost the signal-bar stop (no preset distance) or the strategy position
        # record: fail-safe latch close, no entry on that path.
        unprotected = in_position and not self._exit_pending and (
            self._stop_price <= 0.0
            or not self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )
        long_sig, short_sig = self._advance(bar, allow_orders=True)
        if self._exit_pending or stop_hit or unprotected:
            if stop_hit:
                self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if long_sig and not is_long:
            side, stop = OrderSide.BUY, low
        elif short_sig and not is_short:
            side, stop = OrderSide.SELL, high
        else:
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close, stop)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, stop)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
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

    def _advance(self, bar: Bar, *, allow_orders: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._closes.appendleft(close)
        streak = int(self.config.consecutive_closes)
        days = int(self.config.days_ago)
        if len(self._closes) <= days:
            return False, False

        long_streak = True
        short_streak = True
        for index in range(streak):
            newer = self._closes[index]
            older = self._closes[index + 1]
            long_streak = long_streak and newer > older
            short_streak = short_streak and newer < older

        ref = self._closes[days]
        long_sig = long_streak and close > ref
        short_sig = short_streak and close < ref
        if not allow_orders:
            return False, False
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        self._stop_price = stop
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self._closes.clear()
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
