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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "low-volatility-directional-buy"


def long_entry_signal(*, fast: float, normal: float, slow: float) -> bool:
    """Return the original Pine long condition without adding crossover logic."""
    return slow > normal and fast > normal


def long_exit_signal(*, close: float, entry_price: float, stop_loss_pct: float, take_profit_pct: float) -> bool:
    """Return whether the bar close is strictly outside the fixed exit bracket.

    Compared scaled by 100 so exact percent boundaries do not miss on float rounding.
    """
    return (
        close * 100.0 < entry_price * (100.0 - stop_loss_pct)
        or close * 100.0 > entry_price * (100.0 + take_profit_pct)
    )


class LowVolatilityDirectionalBuyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ low-volatility directional long strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 50
    normal_period: PositiveInt = 100
    slow_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 4.0
    take_profit_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class LowVolatilityDirectionalBuy(Strategy):
    """Long-only SMA alignment strategy with close-based fixed exits.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The close-based stop and target
    are measured from the actual average entry price of the cached position
    (restart-safe); a breach cancels open orders and closes reduce-only through a
    persistent latch until actually flat with nothing pending, with no entry on
    that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill exits and
    exit latch.
    """

    def __init__(self, config: LowVolatilityDirectionalBuyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._fast = SimpleMovingAverage(int(config.fast_period))
        self._normal = SimpleMovingAverage(int(config.normal_period))
        self._slow = SimpleMovingAverage(int(config.slow_period))
        self._exit_pending = False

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        close = bar.close.as_double()
        self._update_indicators(close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exit_hit = is_long and self._exit_hit(close)
        if self._exit_pending or exit_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if not self._indicators_ready() or self._has_pending_orders() or is_long:
            return
        if long_entry_signal(
            fast=float(self._fast.value),
            normal=float(self._normal.value),
            slow=float(self._slow.value),
        ):
            quantity = self._qty(close)
            if quantity is not None:
                self.submit_order(
                    self.order_factory.market(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.BUY,
                        quantity=quantity,
                    ),
                )

    def _exit_hit(self, close: float) -> bool:
        """Close-based stop/target from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return long_exit_signal(
            close=close,
            entry_price=entry,
            stop_loss_pct=float(self.config.stop_loss_pct),
            take_profit_pct=float(self.config.take_profit_pct),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _update_indicators(self, close: float) -> None:
        self._fast.update_raw(close)
        self._normal.update_raw(close)
        self._slow.update_raw(close)

    def _indicators_ready(self) -> bool:
        return self._fast.initialized and self._normal.initialized and self._slow.initialized

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._normal.reset()
        self._slow.reset()
        self._exit_pending = False
