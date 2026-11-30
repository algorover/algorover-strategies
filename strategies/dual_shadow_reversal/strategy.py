from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-shadow-reversal"


class DualShadowReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the representable FMZ inputs and managed execution sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    bars_until_close: PositiveInt = 1
    backtest_on_twice_alert: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0007336


@dataclass(frozen=True)
class _Candle:
    """Minimal completed-bar values required by the Pine conditions."""

    open: float
    high: float
    low: float
    close: float


class DualShadowReversal(Strategy):
    """Long-only shadowless-candle strategy with a resettable bar exit.

    The single long entry is a limit order at the signal close, sized only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot; a
    resting entry counts as reserved exposure and blocks further signals. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar low breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualShadowReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._previous: _Candle | None = None
        self._two_bars_ago: _Candle | None = None
        self._bars_since_single_signal: int | None = None
        self._exit_pending = False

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
            self._advance_pattern(self._candle(data))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        current = self._candle(bar)
        should_enter, should_close = self._advance_pattern(current)
        has_position = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = has_position or is_short
        stop_hit = in_position and (is_short or self._stop_hit(current.low))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            has_position = False
        if self._has_pending():
            return

        if has_position:
            if should_close:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if should_enter:
            self._enter_long(current.close)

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
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _advance_pattern(self, current: _Candle) -> tuple[bool, bool]:
        """Advance completed-bar state and return entry and close decisions."""
        current_up = self._is_up(current, self._previous)
        current_down = self._is_down(current, self._previous)
        previous_up = self._is_up(self._previous, self._two_bars_ago)
        should_enter = current_up and (
            not self.config.backtest_on_twice_alert or previous_up
        )

        self._bars_since_single_signal = self._next_bars_since_signal(
            self._bars_since_single_signal,
            current_up or current_down,
        )
        should_close = self._bars_since_single_signal == self.config.bars_until_close

        self._two_bars_ago = self._previous
        self._previous = current
        return should_enter, should_close

    @staticmethod
    def _is_up(current: _Candle | None, previous: _Candle | None) -> bool:
        """Match the FMZ bullish shadowless-candle condition exactly."""
        return bool(
            current is not None
            and previous is not None
            and current.close > previous.close
            and current.low >= current.open
            and current.high <= current.close
        )

    @staticmethod
    def _is_down(current: _Candle | None, previous: _Candle | None) -> bool:
        """Match the FMZ bearish shadowless-candle condition exactly."""
        return bool(
            current is not None
            and previous is not None
            and current.close < previous.close
            and current.low >= current.close
            and current.high <= current.open
        )

    @staticmethod
    def _next_bars_since_signal(previous: int | None, has_signal: bool) -> int | None:
        """Implement Pine barssince for the combined up-or-down condition."""
        if has_signal:
            return 0
        return None if previous is None else previous + 1

    @staticmethod
    def _candle(bar: Bar) -> _Candle:
        return _Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _enter_long(self, limit_price: float) -> None:
        assert self.instrument is not None
        try:
            price = self.instrument.make_price(limit_price)
        except ValueError:
            self.log.warning("Limit price is invalid for the instrument")
            return
        quantity = self._qty(limit_price)
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=price,
        )
        self.submit_order(order)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._previous = None
        self._two_bars_ago = None
        self._bars_since_single_signal = None
