from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


STRATEGY_SLUG = "dual-ema-crossover-optimizer"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


class DualEmaCrossoverOptimizerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 6
    slow_ema_period: PositiveInt = 16
    trade_direction: str = "Both"
    profit_long_percent: float = 4.0
    profit_short_percent: float = 4.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00078


class DualEmaCrossoverOptimizer(Strategy):
    """Trade confirmed fast/slow EMA crosses in both directions.

    The FMZ source computes a direction selector and two profit targets but does
    not use them in any order condition. They remain configurable source inputs
    without changing execution behavior.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. The source's doubled-quantity netting reversal is
    replaced by a reduce-only close first; the new side opens only after
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) is checked on completed bars from the
    actual average fill and latches a reduce-only exit until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    ``order_quantity``; close-then-open reversal; stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualEmaCrossoverOptimizerConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period < 1 or config.slow_ema_period < 1:
            raise ValueError("EMA periods must be positive")
        if config.trade_direction not in {"Long", "Short", "Both"}:
            raise ValueError("trade_direction must be Long, Short, or Both")
        if config.profit_long_percent < 0.0 or config.profit_short_percent < 0.0:
            raise ValueError("Profit percentages must be non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

        self.instrument: Instrument | None = None
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._previous_relation: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        signal = self._advance_signal(bar)
        blocked, is_long, is_short = self._guard(bar)
        if blocked or signal is None or self._has_pending():
            return

        close = bar.close.as_double()
        long_entry = signal["long_cross"] and signal["bullish_candle"]
        short_entry = signal["short_cross"] and signal["bearish_candle"]

        if not is_long and not is_short:
            if long_entry:
                self._enter(OrderSide.BUY, close)
            elif short_entry:
                self._enter(OrderSide.SELL, close)
            return

        if is_long and signal["short_cross"]:
            if short_entry:
                self._route(OrderSide.SELL, close, is_long=is_long, is_short=is_short)
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_short and signal["long_cross"]:
            if long_entry:
                self._route(OrderSide.BUY, close, is_long=is_long, is_short=is_short)
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _route(self, side: OrderSide | None, close: float, *, is_long: bool, is_short: bool) -> None:
        """Enter when flat; for an opposite side close reduce-only first and defer the entry."""
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _guard(self, bar: Bar) -> tuple[bool, bool, bool]:
        """Run the stop/latch path. Returns (blocked, is_long, is_short)."""
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return True, is_long, is_short
            return False, False, False
        return False, is_long, is_short

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance_signal(self, bar: Bar) -> dict[str, bool] | None:
        """Return cross and candle confirmation flags after updating both EMAs."""
        self._fast_ema.update_raw(bar.close.as_double())
        self._slow_ema.update_raw(bar.close.as_double())
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            return None

        relation = self._relation(float(self._fast_ema.value), float(self._slow_ema.value))
        previous = self._previous_relation
        self._previous_relation = relation
        if previous is None:
            return None
        return self._signal_flags(
            previous_relation=previous,
            current_relation=relation,
            open_price=bar.open.as_double(),
            close_price=bar.close.as_double(),
        )

    @staticmethod
    def _relation(fast_ema: float, slow_ema: float) -> int:
        if fast_ema > slow_ema:
            return 1
        if fast_ema < slow_ema:
            return -1
        return 0

    @staticmethod
    def _signal_flags(
        previous_relation: int,
        current_relation: int,
        open_price: float,
        close_price: float,
    ) -> dict[str, bool]:
        """Model Pine crossover rules, including equality on the prior bar."""
        return {
            "long_cross": current_relation > 0 and previous_relation <= 0,
            "short_cross": current_relation < 0 and previous_relation >= 0,
            "bullish_candle": close_price > open_price,
            "bearish_candle": close_price < open_price,
        }

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._previous_relation = None
