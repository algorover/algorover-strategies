from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mean-reversion-consecutive-candle-reversal"


def update_consecutive_counts(
    previous_close: float | None,
    close: float,
    above_count: int,
    below_count: int,
) -> tuple[int, int]:
    """Return the consecutive higher-close and lower-close counts."""
    if previous_close is None:
        return 0, 0
    if close > previous_close:
        return above_count + 1, 0
    if close < previous_close:
        return 0, below_count + 1
    return 0, 0


def signal_state(
    above_count: int,
    below_count: int,
    close: float,
    ema_value: float,
    buy_trigger: int,
    sell_trigger: int,
    use_ema_filter: bool,
) -> tuple[bool, bool]:
    """Return the source entry and exit conditions for one completed bar."""
    enter_long = below_count >= buy_trigger
    if use_ema_filter:
        enter_long = enter_long and close > ema_value
    exit_long = above_count >= sell_trigger
    return enter_long, exit_long


class MeanReversionConsecutiveCandleReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the consecutive-candle mean-reversion strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    buy_trigger: PositiveInt = 3
    sell_trigger: PositiveInt = 3
    use_ema_filter: bool = False
    ema_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 20.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 20.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class MeanReversionConsecutiveCandleReversal(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 482589.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy 200 percent of equity =
    leverage 20 x order_fraction 0.1 of initial_capital, no longer compounding account
    equity). The source has no loss exit, so a percent stop from the actual average
    entry is added (restart-safe; a net position without a strategy position record is
    closed) and latches (cancel open orders, keep closing reduce-only) until actually
    flat with nothing pending. Shutdown now also closes the position reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, added average-entry
    percent stop, exit latch and reduce-only shutdown close.
    """

    def __init__(self, config: MeanReversionConsecutiveCandleReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.previous_close: float | None = None
        self.above_count = 0
        self.below_count = 0
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_bar_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self._update_bar_state(close)
        in_trade = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = in_trade or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_trade and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit or (in_position and not in_trade):
            # A net short is never opened by this long-only strategy: close it too.
            if self._latch_exit(in_position):
                return
            in_trade = False
        if self.config.use_ema_filter and not self.ema.initialized:
            return

        enter_long, exit_long = signal_state(
            self.above_count,
            self.below_count,
            close,
            self.ema.value,
            self.config.buy_trigger,
            self.config.sell_trigger,
            self.config.use_ema_filter,
        )
        if enter_long and not in_trade and not self._has_pending_orders():
            self._submit_entry(close)
        if exit_long and in_trade:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return low * 100.0 <= avg * (100.0 - float(self.config.stop_loss_pct))

    def _update_bar_state(self, close: float) -> None:
        """Update the EMA and the two mutually exclusive close streaks."""
        self.ema.update_raw(close)
        self.above_count, self.below_count = update_consecutive_counts(
            self.previous_close,
            close,
            self.above_count,
            self.below_count,
        )
        self.previous_close = close

    def _has_pending_orders(self) -> bool:
        return self._has_pending()

    def _submit_entry(self, close: float) -> None:
        """Submit one managed-size long market entry; only called when not long."""
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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
        self.ema.reset()
        self.previous_close = None
        self.above_count = 0
        self.below_count = 0
        self._exit_pending = False
