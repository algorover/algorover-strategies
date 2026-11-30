from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "double-7-days-breakout-strategy"


def _long_stop_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; unknown entry fails closed."""
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


class Double7DaysBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_lookback: PositiveInt = 7
    exit_lookback: PositiveInt = 7
    sma_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Double7DaysBreakoutStrategy(Strategy):
    """Long-only pullback strategy using prior-close breakout levels.

    The current close is included in the SMA but excluded from both breakout
    windows, matching Pine's ``lowest(close[1], n)`` and
    ``highest(close[1], n)`` expressions on one-hour bars.

    Managed runtime: one long position sized by the shared capital-fraction decision
    against the Runtime exposure snapshot; position state comes from the portfolio
    rather than a submit-time flag. The added ``stop_loss_pct`` loss exit (not in the
    source) and the source breakout exit cancel open orders and close reduce-only
    through a latch that holds until the position is actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: Double7DaysBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._prior_closes: deque[float] = deque(
            maxlen=max(int(config.entry_lookback), int(config.exit_lookback)),
        )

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
            self._record_close(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self._sma.update_raw(close)
        ready = self._sma.initialized and len(self._prior_closes) >= max(
            int(self.config.entry_lookback),
            int(self.config.exit_lookback),
        )
        enter = exit_position = False
        if ready:
            enter, exit_position = self.source_signals(
                close=close,
                sma_value=float(self._sma.value),
                prior_closes=tuple(self._prior_closes),
                entry_lookback=int(self.config.entry_lookback),
                exit_lookback=int(self.config.exit_lookback),
            )
        self._prior_closes.append(close)

        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        stop_hit = in_position and self._stop_required(bar)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if not ready or self._has_pending():
            return
        if enter and not in_position:
            self._enter_long(close)
        elif exit_position and in_position:
            self._latch_exit(in_position)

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

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_long:
            # Unknown or non-long exposure in a long-only strategy: exit rather than hold.
            return True
        return _long_stop_hit(
            float(positions[0].avg_px_open), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    @staticmethod
    def source_signals(
        *,
        close: float,
        sma_value: float,
        prior_closes: Sequence[float],
        entry_lookback: int,
        exit_lookback: int,
    ) -> tuple[bool, bool]:
        """Return the source entry and exit predicates for one completed bar."""
        entry_level = min(prior_closes[-entry_lookback:])
        exit_level = max(prior_closes[-exit_lookback:])
        return close > sma_value and close < entry_level, close > exit_level

    def _record_close(self, close: float) -> None:
        self._sma.update_raw(close)
        self._prior_closes.append(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _quantity(self, price: float):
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
        self._sma.reset()
        self._prior_closes.clear()
        self._exit_pending = False
