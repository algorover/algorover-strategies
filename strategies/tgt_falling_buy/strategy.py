from __future__ import annotations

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


STRATEGY_SLUG = "tgt-falling-buy"


def close_change_pct(previous_close: float, close: float) -> float:
    """Return the close-to-close percentage change used by the FMZ signal."""
    if previous_close <= 0.0:
        raise ValueError("previous_close must be positive")
    return (close - previous_close) / previous_close * 100.0


def has_falling_buy_signal(
    previous_close: float,
    close: float,
    decline_threshold_pct: float,
) -> bool:
    """Return whether the current close fell strictly beyond the threshold."""
    return close_change_pct(previous_close, close) < -decline_threshold_pct


def has_profitable_exit_signal(entry_price: float, close: float) -> bool:
    """Return whether the close is strictly above the recorded entry price."""
    return close > entry_price


def long_stop_loss_hit(low: float, average: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar low reached the percent stop below the average fill.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if average <= 0.0:
        return False
    return low * 100.0 <= average * (100.0 - stop_loss_pct)


class TgtFallingBuyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    decline_threshold_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.012


class TgtFallingBuy(Strategy):
    """Buy a close-to-close decline beyond 5% and exit above entry.

    The source uses daily bars, long-only market orders, a synthetic balance of
    1,000 quote units for sizing, and no stop loss. Its candle-color condition
    also checks for a negative candle, but that condition does not gate orders.

    Changelog 2026-09-26: Strategy Refactor V3. The single long entry is sized by the
    shared managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` 0.01 of ``initial_capital`` 100000 replaces the synthetic
    1,000-unit balance (which the source compounded with PnL). The source has no
    loss exit, so ``stop_loss_pct`` from the actual average fill is checked on
    completed bars; it cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: TgtFallingBuyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._previous_close: float | None = None
        self._entry_price: float | None = None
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
            self._previous_close = data.close.as_double()

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        previous_close = self._previous_close
        self._previous_close = close
        if previous_close is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        average = self._average_entry() if is_long else None
        if average is not None:
            self._entry_price = average
        stop_now = is_long and long_stop_loss_hit(
            bar.low.as_double(), average or 0.0, float(self.config.stop_loss_pct),
        )
        if stop_now or self._exit_pending:
            if self._latch_exit(is_long) or stop_now:
                return
            is_long = False
        falling_signal = has_falling_buy_signal(
            previous_close,
            close,
            float(self.config.decline_threshold_pct),
        )

        if falling_signal:
            if not is_long and not self._has_pending_orders():
                quantity = self._qty(close)
                if quantity is not None:
                    self.submit_order(
                        self.order_factory.market(
                            instrument_id=self.config.instrument_id,
                            order_side=OrderSide.BUY,
                            quantity=quantity,
                        ),
                    )
                    self._entry_price = close

        if (
            is_long
            and self._entry_price is not None
            and has_profitable_exit_signal(self._entry_price, close)
            and not self._has_pending_orders()
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._entry_price = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
        """Size the entry from the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _has_pending_orders(self) -> bool:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._previous_close = None
        self._entry_price = None
        self._exit_pending = False
