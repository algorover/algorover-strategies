from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-candle-penetration"


def next_ema(previous_ema: float | None, close: float, period: int) -> float:
    """Return the next Pine-compatible EMA value, seeded by the first close."""
    if previous_ema is None:
        return close
    alpha = 2.0 / (period + 1.0)
    return alpha * close + (1.0 - alpha) * previous_ema


def ema_candle_buy_signal(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    ema: float,
    previous_close: float | None,
    previous_ema: float | None,
    body_penetration_ratio: float,
    max_wick_ratio: float,
) -> bool:
    """Return the source long-entry signal for the current closed bar."""
    if previous_close is None or previous_ema is None:
        return False

    total_candle_length = high - low
    if total_candle_length <= 0.0:
        return False

    body = close - open_price
    upper_wick = high - close
    lower_wick = open_price - low
    crossing_ema = close > ema and previous_close <= previous_ema
    body_crossed_ema = (
        body * body_penetration_ratio <= close - ema
        and close > ema
    )
    wick_ratio = (upper_wick + lower_wick) / total_candle_length
    return (
        close > open_price
        and crossing_ema
        and body_crossed_ema
        and wick_ratio <= max_wick_ratio
    )


class EmaCrossCandlePenetrationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 475630."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 14
    body_penetration_ratio: PositiveFloat = 0.5
    max_wick_ratio: PositiveFloat = 0.4
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 29
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.25


class EmaCrossCandlePenetration(Strategy):
    """Enter one long position on the source EMA and candle-shape signal.

    Sizing (Strategy Refactor V3): the single entry is one ``order_fraction`` of
    ``initial_capital x leverage`` through the shared managed decision with the
    Runtime exposure snapshot; no entry while any position or order is live. The
    source defines no exit; the added ``stop_loss_pct`` loss exit closes the
    actual position reduce-only when a completed bar low breaches the percentage
    below the actual average fill (``avg_px_open``, so it also covers a position
    found after restart), then latches (cancel orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-26: V3 managed sizing replaces the fixed 1-unit
    ``trade_size``; stop_loss_pct loss exit and exit latch added.
    """

    def __init__(self, config: EmaCrossCandlePenetrationConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema: float | None = None
        self._previous_close: float | None = None
        self._exit_pending = False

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy_signal = self._update_signal(bar)
        in_position = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(in_position):
                return
        if not buy_signal or self._has_exposure_or_pending_order():
            return

        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _update_signal(self, bar: Bar) -> bool:
        """Advance EMA state and return the signal for one closed bar."""
        close = bar.close.as_double()
        previous_ema = self._ema
        ema = next_ema(previous_ema, close, int(self.config.ema_period))
        signal = ema_candle_buy_signal(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            ema=ema,
            previous_close=self._previous_close,
            previous_ema=previous_ema,
            body_penetration_ratio=float(self.config.body_penetration_ratio),
            max_wick_ratio=float(self.config.max_wick_ratio),
        )
        self._ema = ema
        self._previous_close = close
        return signal

    def _has_exposure_or_pending_order(self) -> bool:
        """Match Pine's zero-pyramiding behavior for the single entry ID."""
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.positions_open(instrument_id=instrument_id)
            or self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net long without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_exposure_or_pending_order():
            return True
        self._exit_pending = False
        return False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema = None
        self._previous_close = None
        self._exit_pending = False
