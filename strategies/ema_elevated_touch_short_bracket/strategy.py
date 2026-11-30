from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-elevated-touch-short-bracket"


class EmaElevatedTouchShortBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 5
    reward_risk_multiple: PositiveFloat = 3.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaElevatedTouchShortBracket(Strategy):
    """Short-only EMA touch with prior-bar bracket stop and reward multiple.

    FMZ index 5100 (突破EMA滑动止损三角策略Elevated-Touch-Short-Triangle-Strategy.md).
    Signal when close above EMA while low crosses down through EMA after the prior bar
    stayed above. Bracket uses prior bar ``open`` as entry reference, prior ``high`` as
    stop, and ``entry - reward_risk_multiple * risk``. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The prior-bar-high stop is fixed at entry and is the loss
    exit; a stop hit cancels open orders and latches reduce-only closing until actually
    flat with nothing pending. A short position without a recorded stop (restart, or a
    net position without a strategy position record) has no preset stop distance to
    rebuild from, so it is closed through the same latch rather than held unprotected.

    Changelog 2026-08-20: initial port; check bracket stop/tp on entry bar (Pine ``strategy.exit``).
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, restart protection.
    """

    def __init__(self, config: EmaElevatedTouchShortBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._prev_bar: deque[tuple[float, float, float, float]] = deque(maxlen=2)
        self._prev_ema: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
        signal = self._advance(bar, trade=True)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_short):
            return
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_short:
            if self._stop_hit(high):
                self._latch_exit(True)
                return
            if self._take_profit_price > 0.0 and low <= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            return

        if signal is None:
            return

        entry_ref, stop_level, target = signal
        risk = stop_level - entry_ref
        if risk <= 0.0:
            return
        close = bar.close.as_double()
        if not self._enter(OrderSide.SELL, close):
            return
        self._stop_price = stop_level
        self._take_profit_price = target
        if high >= self._stop_price:
            self._latch_exit(self.portfolio.is_net_short(self.config.instrument_id))
        elif self._take_profit_price > 0.0 and low <= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()

    def _stop_hit(self, high: float) -> bool:
        """Recorded prior-bar-high stop; without one the short is closed, never held unprotected."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0:
            return True
        return high >= self._stop_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._clear_brackets()
        return False

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[float, float, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema.update_raw(close)
        if not self._ema.initialized:
            self._prev_bar.append((open_, high, low, close))
            self._prev_ema = float(self._ema.value)
            return None

        ema = float(self._ema.value)
        prev_ema = self._prev_ema
        signal: tuple[float, float, float] | None = None
        if trade and prev_ema is not None and len(self._prev_bar) >= 1:
            prev_open, prev_high, prev_low, prev_close = self._prev_bar[-1]
            short_condition = (
                close > ema
                and low <= ema
                and prev_low > prev_ema
                and prev_close > prev_ema
            )
            if short_condition:
                entry_ref = prev_open
                stop_level = prev_high
                risk = stop_level - entry_ref
                target = entry_ref - float(self.config.reward_risk_multiple) * risk
                signal = (entry_ref, stop_level, target)

        self._prev_bar.append((open_, high, low, close))
        self._prev_ema = ema
        return signal

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._ema.reset()
        self._prev_bar.clear()
        self._prev_ema = None
        self._clear_brackets()
        self._exit_pending = False
