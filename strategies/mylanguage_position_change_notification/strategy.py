from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Deque

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mylanguage-position-change-notification"


class MyLanguagePositionChangeNotificationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MyLanguage channel reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    high_period: PositiveInt = 10
    low_period: PositiveInt = 15
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.87


def channel_reversal_signal(
    close: float,
    prior_highs: list[float],
    prior_lows: list[float],
    high_period: int,
    low_period: int,
) -> OrderSide | None:
    """Return the FMZ target side using only bars completed before the signal bar."""
    if len(prior_highs) < high_period or len(prior_lows) < low_period:
        return None
    if close > max(prior_highs[-high_period:]):
        return OrderSide.SELL
    if close < min(prior_lows[-low_period:]):
        return OrderSide.BUY
    return None


class MyLanguagePositionChangeNotification(Strategy):
    """Reverse position direction on asymmetric channel breakouts.

    The FMZ SPK instruction targets a short position after an upper breakout,
    while BPK targets a long position after a lower breakout. AUTOFILTER keeps
    repeated signals from adding to an existing position in the same direction.

    Managed runtime (Strategy Refactor V3): every opening is sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot. The legacy
    fixed 1 BTC ``trade_size`` maps to ``order_fraction`` 0.639246 (1 x median daily
    close 63924.6 USDT, 2026-05-22..2026-08-19, / 100000 at leverage 1). Reversals
    close reduce-only first and open from ``on_position_closed`` only when flat with
    no pending orders. The source has no loss exit, so an added ``stop_loss_pct``
    stop from the actual average fill cancels open orders and latches reduce-only
    closing until flat (no entry on that path).
    """

    def __init__(self, config: MyLanguagePositionChangeNotificationConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._highs: Deque[float] = deque(maxlen=config.high_period)
        self._lows: Deque[float] = deque(maxlen=config.low_period)
        self._pending_side: OrderSide | None = None
        self._last_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self._last_price = close
        signal = channel_reversal_signal(
            close=close,
            prior_highs=list(self._highs),
            prior_lows=list(self._lows),
            high_period=self.config.high_period,
            low_period=self.config.low_period,
        )
        self._append_bar(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        ):
            self._latch_exit(in_position)
            return
        if signal is None or self._has_active_order():
            return

        if signal == OrderSide.SELL:
            if self.portfolio.is_net_short(self.config.instrument_id):
                return
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._reverse_after_close(OrderSide.SELL)
                return
        else:
            if self.portfolio.is_net_long(self.config.instrument_id):
                return
            if self.portfolio.is_net_short(self.config.instrument_id):
                self._reverse_after_close(OrderSide.BUY)
                return

        self._enter(signal)

    def on_position_opened(self, event) -> None:
        self.log.info(f"Position changed: {event.instrument_id} {event.quantity}")

    def on_position_closed(self, event) -> None:
        self.log.info(f"Position changed: {event.instrument_id} 0")
        pending_side = self._pending_side
        self._pending_side = None
        if pending_side is None or self._last_price is None:
            return
        if self._exit_pending or not self._is_flat() or self._has_active_order():
            return
        self._enter(pending_side)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_active_order():
            self._exit_pending = False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _append_bar(self, bar: Bar) -> None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())

    def _has_active_order(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reverse_after_close(self, target_side: OrderSide) -> None:
        self._pending_side = target_side
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        if self._last_price is None:
            return
        quantity = self._qty(self._last_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._pending_side = None
        self._last_price = None
