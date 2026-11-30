from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import NonNegativeInt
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


def terminal_exit_bar_index(expected_backtest_bars: int, terminal_exit_bars: int) -> int:
    """Return the Pine ``last_bar_index - terminal_exit_bars`` bar index."""
    return expected_backtest_bars - 1 - terminal_exit_bars


class DailyContributionTerminalExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.002
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.22
    terminal_exit_bars: PositiveInt = 2
    expected_backtest_bars: PositiveInt = 90
    warmup_days: NonNegativeInt = 0


class DailyContributionTerminalExitLong(Strategy):
    """Daily fixed-dollar DCA with a terminal full exit near backtest end.

    FMZ index 4388 (定期定额累积均价策略Dollar-Cost-Averaging-Strategy.md).
    Executable Pine buys ``int(buy_dollars/close)`` every bar and fully exits at
    ``bar_index == last_bar_index - 2``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``expected_backtest_bars`` must match
    ``backtest.days`` so the terminal exit fires on the same bar index as Pine.
    V3 stops contributions at the terminal boundary and repeatedly reduces
    remaining exposure; historical warmup never submits contributions.
    """

    def __init__(self, config: DailyContributionTerminalExitLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if terminal_exit_bar_index(config.expected_backtest_bars, config.terminal_exit_bars) <= 0:
            raise ValueError("terminal exit must follow at least one contribution bar")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bar_index = -1
        self._terminal_exit_done = False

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
        # Contributions and terminal counting begin only on live/replay signal bars.
        pass

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._handle_bar(bar)

    def _handle_bar(self, bar: Bar) -> None:
        self._bar_index += 1
        if self._maybe_terminal_exit():
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        if close <= 0.0:
            return
        self._submit_contribution(close)

    def _maybe_terminal_exit(self) -> bool:
        exit_bar_index = terminal_exit_bar_index(
            int(self.config.expected_backtest_bars), int(self.config.terminal_exit_bars),
        )
        if self._bar_index < exit_bar_index and not self._terminal_exit_done:
            return False
        self._terminal_exit_done = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def _submit_contribution(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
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
                strategy_slug="daily-contribution-terminal-exit-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-contribution-terminal-exit-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bar_index = -1
        self._terminal_exit_done = False
