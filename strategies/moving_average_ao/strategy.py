from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "moving-average-ao"


def _signal_state(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    close: float,
    previous_ao_difference: float,
    ao_difference: float,
) -> tuple[bool, bool]:
    """Return the Pine long-entry and long-exit conditions."""
    crossed_above = previous_fast <= previous_slow and fast > slow
    ao_is_rising = ao_difference > previous_ao_difference
    enter_long = crossed_above and close > slow and ao_is_rising
    exit_long = fast < slow and close < slow and not ao_is_rising
    return enter_long, exit_long


class MovingAverageAoConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 8
    slow_sma_period: PositiveInt = 20
    ao_fast_period: PositiveInt = 5
    ao_slow_period: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MovingAverageAo(Strategy):
    """Long-only moving-average crossover confirmed by a rising AO difference.

    This ports FMZ strategy 426500 on its source 30-minute bars. A fast EMA
    crossing above a slow SMA enters long when the close is above the slow SMA
    and the AO difference is rising. The long closes after both averages and
    price turn bearish while the AO difference is not rising.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the full
    account-balance notional fraction 1.0). The source has no loss exit, so
    ``stop_loss_pct`` closes when a completed bar low breaches that distance below the
    actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MovingAverageAoConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_sma = SimpleMovingAverage(int(config.slow_sma_period))
        self._ao_fast_sma = SimpleMovingAverage(int(config.ao_fast_period))
        self._ao_slow_sma = SimpleMovingAverage(int(config.ao_slow_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._previous_ao_difference: float | None = None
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signals = self._process_bar(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        enter_long, exit_long = signals
        if enter_long and not is_long:
            self._enter_long(bar.close.as_double())
        elif exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        midpoint = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._fast_ema.update_raw(close)
        self._slow_sma.update_raw(close)
        self._ao_fast_sma.update_raw(midpoint)
        self._ao_slow_sma.update_raw(midpoint)

        if not all(
            indicator.initialized
            for indicator in (
                self._fast_ema,
                self._slow_sma,
                self._ao_fast_sma,
                self._ao_slow_sma,
            )
        ):
            return None

        fast = float(self._fast_ema.value)
        slow = float(self._slow_sma.value)
        ao_difference = float(self._ao_fast_sma.value - self._ao_slow_sma.value)
        if (
            self._previous_fast is None
            or self._previous_slow is None
            or self._previous_ao_difference is None
        ):
            self._previous_fast = fast
            self._previous_slow = slow
            self._previous_ao_difference = ao_difference
            return None

        signals = _signal_state(
            self._previous_fast,
            self._previous_slow,
            fast,
            slow,
            close,
            self._previous_ao_difference,
            ao_difference,
        )
        self._previous_fast = fast
        self._previous_slow = slow
        self._previous_ao_difference = ao_difference
        return signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._fast_ema.reset()
        self._slow_sma.reset()
        self._ao_fast_sma.reset()
        self._ao_slow_sma.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._previous_ao_difference = None
        self._exit_pending = False
