from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-dynamic-position-averaging"
# Source legs: the initial 1x entry plus one 2x and one 4x addition per cycle.
MAX_CYCLE_MULTIPLIER_SUM = 1 + 2 + 4


def entry_multipliers(
    close: float,
    initial_entry_price: float | None,
    completed_level: int,
) -> tuple[int, ...]:
    """Return source-order multipliers due on the current close."""
    if initial_entry_price is None:
        return (1,)
    due: list[int] = []
    if completed_level < 1 and close < initial_entry_price * 0.995:
        due.append(2)
    if completed_level < 2 and close < initial_entry_price * 0.990:
        due.append(4)
    return tuple(due)


def take_profit_reached(close: float, average_entry_price: float, target_pct: float) -> bool:
    """Evaluate the Pine close-based profit condition."""
    return (close - average_entry_price) / average_entry_price >= target_pct / 100.0


def percent_stop_breached(*, average_entry: float, low: float, stop_loss_pct: float) -> bool:
    """Long stop: the completed bar low trades stop_loss_pct below the average fill."""
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


class RsiDynamicPositionAveragingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold_threshold: PositiveFloat = 30.0
    profit_target_pct: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42


class RsiDynamicPositionAveraging(Strategy):
    """RSI long entry with two price-level position additions and profit exit.

    FMZ 441137 enters long when hourly RSI is below the oversold threshold.
    It submits one 2x addition below 99.5% of the initial entry and one 4x
    addition below 99.0%. The complete position closes when the bar close is
    at least the configured percentage above its average entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the
    account-balance ``initial_investment_fraction``: each leg is ``order_fraction``
    times its source multiplier (1, 2, 4) with same-bar legs counted against the
    cap. The source defines no stop loss; an added ``stop_loss_pct`` from the
    average fill latches reduce-only closes. A long without recorded cycle state
    (for example after a restart) takes no additions.
    """

    def __init__(self, config: RsiDynamicPositionAveragingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("exposure envelope must not exceed 1")
        if config.order_fraction * MAX_CYCLE_MULTIPLIER_SUM > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x 7 cycle legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._initial_entry_price: float | None = None
        self._completed_level = 0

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
            self._rsi.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self._rsi.update_raw(close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long:
            average_entry = self._average_entry_price()
            if average_entry is None or percent_stop_breached(
                average_entry=average_entry,
                low=bar.low.as_double(),
                stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                self._latch_exit(True)
                return
        if not self._rsi.initialized:
            return

        if is_long:
            average_entry = self._average_entry_price()
            if average_entry is not None and take_profit_reached(
                close,
                average_entry,
                float(self.config.profit_target_pct),
            ):
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_cycle()
                return

            if self._initial_entry_price is None:
                # No recorded cycle state (e.g. restart): never add unbounded legs.
                return
            multipliers = entry_multipliers(
                close,
                self._initial_entry_price,
                self._completed_level,
            )
            if multipliers and not self._has_pending():
                prior_legs: list[tuple[str, float]] = []
                for multiplier in multipliers:
                    self._submit_entry(close, multiplier, prior_legs)
                self._completed_level = 2 if 4 in multipliers else 1
            return

        if self._initial_entry_price is not None:
            self._reset_cycle()
        if float(self._rsi.value) < self.config.oversold_threshold and not self._has_pending():
            self._submit_entry(close, 1)
            self._initial_entry_price = close

    def _has_pending(self) -> bool:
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

    def _submit_entry(
        self,
        price: float,
        multiplier: int,
        prior_legs: list[tuple[str, float]] | None = None,
    ) -> None:
        """Submit one sized leg; same-bar legs are appended to ``prior_legs``."""
        legs = prior_legs if prior_legs is not None else []
        quantity = self._quantity(price, float(multiplier), tuple(legs))
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)
        legs.append(
            (str(order.client_order_id),
             float(quantity) * price * float(self.instrument.multiplier)),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_cycle()
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _quantity(
        self,
        price: float,
        size_multiplier: float = 1.0,
        prior_legs: tuple[tuple[str, float], ...] = (),
    ):
        """Size one leg from the Runtime snapshot plus this bar's earlier legs.

        Earlier legs are excluded from the snapshot and added back explicitly at their
        submitted notional so a leg is counted exactly once whether or not the Runtime
        has already reserved it.
        """
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": reserved,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        weighted_total = 0.0
        total_quantity = 0.0
        for position in positions:
            quantity = position.quantity.as_double()
            weighted_total += float(position.avg_px_open) * quantity
            total_quantity += quantity
        return weighted_total / total_quantity if total_quantity > 0.0 else None

    def _reset_cycle(self) -> None:
        self._initial_entry_price = None
        self._completed_level = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._rsi.reset()
        self._reset_cycle()
