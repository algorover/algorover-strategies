from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _PriceChangeSnapshot:
    """Return the completed-bar rate and the current long-stop candidate."""

    price_change: float | None
    stop_candidate: float


class _PriceChangeSignal:
    """Reproduce the completed-bar calculations from the FMZ Pine source."""

    def __init__(self, stop_lookback: int) -> None:
        self.previous_close: float | None = None
        self.lows: deque[float] = deque(maxlen=stop_lookback)

    def update(self, *, low: float, close: float) -> _PriceChangeSnapshot:
        price_change = None
        if self.previous_close is not None:
            price_change = close / self.previous_close - 1.0
        self.previous_close = close
        self.lows.append(low)
        return _PriceChangeSnapshot(price_change, min(self.lows))

    def reset(self) -> None:
        self.previous_close = None
        self.lows.clear()


def _evaluate_conditions(
    *,
    price_change: float,
    threshold: float,
    source_position: int | None,
) -> tuple[bool, bool]:
    """Return Pine-compatible long-entry and long-close signal flags."""

    buy_condition = price_change >= threshold and source_position in (None, -1)
    sell_condition = price_change <= -threshold and source_position in (None, 1)
    return buy_condition, sell_condition


STRATEGY_SLUG = "dynamic-threshold-price-change-breakout-06f5952d"


class DynamicThresholdPriceChangeBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily price-change breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    change_threshold: PositiveFloat = 0.1
    stop_lookback: PositiveInt = 6
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.031


class DynamicThresholdPriceChangeBreakout(Strategy):
    """Enter long on a positive price jump and close on reversal or stop.

    Managed runtime contract: one long position opened only when flat with no
    working orders and sized by the shared capital-fraction decision against the
    Runtime exposure snapshot. A reversal close or the six-bar-low stop latches a
    reduce-only exit (open orders canceled) until actually flat with no pending
    orders; no entry is made on that path. After a restart a position without its
    swing-low stop (or without a strategy position record) is latch-closed.
    """

    def __init__(self, config: DynamicThresholdPriceChangeBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.change_threshold <= 1.0:
            raise ValueError("change_threshold must be between 0.0001 and 1.0")
        self.instrument: Instrument | None = None
        self._signal = _PriceChangeSignal(config.stop_lookback)
        # Pine uses 1 for a submitted long and -1 after any close condition.
        self._source_position: int | None = None
        self._long_stop: float | None = None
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

    def _update_signal(self, bar: Bar) -> _PriceChangeSnapshot:
        return self._signal.update(
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        snapshot = self._update_signal(bar)
        if not self._exit_pending and self._protection_missing():
            # Restart lost the swing-low stop (no preset distance): fail-safe latch close.
            self._exit_pending = True
            self._source_position = -1
        if self._exit_pending:
            self._drive_exit()
            return
        if snapshot.price_change is None:
            return

        buy_condition, sell_condition = _evaluate_conditions(
            price_change=snapshot.price_change,
            threshold=self.config.change_threshold,
            source_position=self._source_position,
        )

        instrument_id = self.config.instrument_id
        if self._exit_pending:
            self._drive_exit()
            return

        if (
            buy_condition
            and not self._has_pending_order()
            and self.portfolio.is_flat(instrument_id)
            and self._submit_long_entry(bar.close.as_double())
        ):
            self._long_stop = snapshot.stop_candidate
            self._source_position = 1

        stop_hit = self._long_stop is not None and bar.low.as_double() < self._long_stop
        if sell_condition or stop_hit:
            if self.portfolio.is_net_long(instrument_id):
                self._exit_pending = True
                self._drive_exit()
            self._source_position = -1

    def _protection_missing(self) -> bool:
        """True when a net position has no stop level or no strategy position record."""
        instrument_id = self.config.instrument_id
        if self.portfolio.is_flat(instrument_id):
            return False
        if self.portfolio.is_net_long(instrument_id) and self._long_stop is None:
            return True
        return not self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)

    def _drive_exit(self) -> None:
        """Cancel orders and close reduce-only until flat with no pending orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending_order():
            self._exit_pending = False

    def _has_pending_order(self) -> bool:
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return True
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _submit_long_entry(self, price: float) -> bool:
        assert self.instrument is not None
        quantity = self._qty(price)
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

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal.reset()
        self._source_position = None
        self._long_stop = None
        self._exit_pending = False
